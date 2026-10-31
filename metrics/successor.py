"""Successor prediction: does each action change the bits the same way?

Sections 5 and 5.1 of `workbench/notes/plans/2026-10-30-evaluation-design.md`.
The effects of an action come from its train transitions. The prediction of
a test transition is (z0 minus DEL) plus ADD. Latplan (JAIR 2022, sections
10.5 and 10.6), Cube-Space AE (Theorem 2), Stern et al. (2025) and C-SWM
(Kipf et al. 2020) name the numbers.

numpy and the standard library, Python 3.6.
"""

import numpy as np

from metrics.sources import clip_of, clip_transitions

UNITS = ("segment", "neighbour")
RULES = ("union", "safe")


def segment_transitions(frame_ids, labels):
    """`(pre, suc, act)`: one transition for each run of one label in a clip.

    A run is a maximal stretch of rows of one clip, in row order, with one
    non-empty label. Its transition goes from its first row to its last row.
    A run of one row gives no transition.
    """
    pre, suc, act = [], [], []
    start, n = 0, len(frame_ids)
    for i in range(1, n + 1):
        if (i == n or clip_of(frame_ids[i]) != clip_of(frame_ids[start])
                or labels[i] != labels[start]):
            if labels[start] != "" and i - 1 > start:
                pre.append(start)
                suc.append(i - 1)
                act.append(labels[start])
            start = i
    return (np.array(pre, dtype=int), np.array(suc, dtype=int),
            np.array(act, dtype=str))


def neighbour_transitions(frame_ids, labels):
    """`(pre, suc, act)`: rows of one clip one frame apart with one label."""
    pre, suc = clip_transitions(frame_ids)
    keep = np.array([labels[p] != "" and labels[p] == labels[s]
                     for p, s in zip(pre, suc)], dtype=bool)
    pre, suc = pre[keep] if len(pre) else pre, suc[keep] if len(suc) else suc
    return pre, suc, np.array([labels[p] for p in pre], dtype=str)


TRANSITIONS = {"segment": segment_transitions,
               "neighbour": neighbour_transitions}


def learn_effects(z0, z1, act, rule="union"):
    """`{action: (add, delete, pre, count)}` from the train transitions.

    The union rule is Cube-Space AE, Theorem 2. The safe rule of SAM learning
    keeps a bit in ADD only if every post-state holds it. It keeps a bit in
    DEL only if no post-state holds it. `pre` holds 1 or 0 where every pre-state agrees
    and -1 elsewhere, the precondition of SAM learning.
    """
    if rule not in RULES:
        raise ValueError("rule %r is not one of %r" % (rule, RULES))
    out = {}
    for a in np.unique(act):
        m = act == a
        b0, b1 = z0[m].astype(bool), z1[m].astype(bool)
        add = (~b0 & b1).any(axis=0)
        dele = (b0 & ~b1).any(axis=0)
        if rule == "safe":
            add &= b1.all(axis=0)
            dele &= (~b1).all(axis=0)
        pre = np.full(z0.shape[1], -1, dtype=np.int8)
        pre[b0.all(axis=0)] = 1
        pre[(~b0).all(axis=0)] = 0
        out[str(a)] = (add, dele, pre, int(m.sum()))
    return out


def predict(z0, act, effects):
    """`(z_hat, known)`: (z0 minus DEL) plus ADD where the action has effects.

    A transition whose action has no train transition keeps z0 and gets
    `known` False.
    """
    z_hat = z0.astype(bool).copy()
    known = np.zeros(len(z0), dtype=bool)
    for i, a in enumerate(act):
        e = effects.get(str(a))
        if e is not None:
            known[i] = True
            z_hat[i] = (z_hat[i] & ~e[1]) | e[0]
    return z_hat.astype(np.int8), known


def hypercube(n_bits=12, n_actions=6, n_transitions=600, seed=0):
    """A positive control: random states of a world with constant effects.

    Each action sets some bits to 1 and others to 0 in any state, the STRIPS
    case without a precondition. Each transition is one clip of two rows with
    the label of its action. The first 70 % of the clips are train and the
    rest test. Returns `(latents, frame_ids, labels, split)`.
    """
    rng = np.random.RandomState(seed)
    add = rng.rand(n_actions, n_bits) < 0.2
    dele = (rng.rand(n_actions, n_bits) < 0.2) & ~add
    z, f, lab, split = [], [], [], []
    cut = int(0.7 * n_transitions)
    for k in range(n_transitions):
        a = rng.randint(n_actions)
        z0 = rng.rand(n_bits) < 0.5
        z1 = (z0 & ~dele[a]) | add[a]
        for t, state in enumerate((z0, z1)):
            z.append(state)
            f.append("h%05d/%06d" % (k, t))
            lab.append("a%d" % a)
            split.append("train" if k < cut else "test")
    return (np.array(z, dtype=np.int8), f, np.array(lab, dtype=str),
            np.array(split))


def effect_counts(z0, z1, z_hat):
    """Per transition `(tp, fp, fn)` of Stern et al. 2025.

    A changed bit is one new literal. TP counts the bits that both the model
    and the data change. FP counts the bits that only the model changes. FN
    counts the bits that only the data changes.
    """
    cm, c = z_hat != z0, z1 != z0
    return (cm & c).sum(axis=1), (cm & ~c).sum(axis=1), (c & ~cm).sum(axis=1)


def stern_pr(tp, fp, fn):
    """`(precision, recall)` from summed counts.

    Stern et al. set P = 1 and R = 0 when TP + FP = 0. We set R = 1 when
    TP + FN = 0 and TP + FP > 0, because nothing changed to recall.
    """
    if tp + fp == 0:
        return 1.0, 0.0
    precision = tp / float(tp + fp)
    recall = 1.0 if tp + fn == 0 else tp / float(tp + fn)
    return precision, recall


def applicable(z0, act, effects):
    """True where z0 holds every fixed literal of the precondition of its action."""
    out = np.zeros(len(z0), dtype=bool)
    for i, a in enumerate(act):
        e = effects.get(str(a))
        if e is not None:
            fixed = e[2] >= 0
            out[i] = bool((z0[i][fixed] == e[2][fixed]).all())
    return out


def ranks(z_hat, z1, candidates, chunk=512):
    """The rank of each true successor among the candidate latents.

    The distance is the Hamming distance. Each candidate closer than the
    truth adds 1, and each other candidate at the same distance adds one
    half. Each true successor must be one of the candidates, or the
    function stops.
    """
    cand_set = {row.tobytes() for row in np.ascontiguousarray(candidates, dtype=np.int8)}
    for row in np.ascontiguousarray(z1, dtype=np.int8):
        if row.tobytes() not in cand_set:
            raise ValueError("a true successor is not one of the candidates")
    cand = candidates.astype(np.float32)
    width = cand.shape[1]
    out = np.empty(len(z_hat))
    for s in range(0, len(z_hat), chunk):
        zh = z_hat[s:s + chunk].astype(np.float32)
        zt = z1[s:s + chunk].astype(np.float32)
        d = width - (zh.dot(cand.T) + (1 - zh).dot((1 - cand).T))
        dt = width - ((zh * zt).sum(axis=1) + ((1 - zh) * (1 - zt)).sum(axis=1))
        closer = (d < dt[:, None] - 0.5).sum(axis=1)
        ties = (np.abs(d - dt[:, None]) < 0.5).sum(axis=1) - 1
        out[s:s + chunk] = 1 + closer + 0.5 * ties
    return out


def xor_summary(effects):
    """The XOR bits of each action and the worst-case action count after
    compilation, as a base-2 logarithm (Latplan section 10.6, adapted)."""
    x = np.array([int((e[0] & e[1]).sum()) for e in effects.values()])
    if len(x) == 0:
        return {"xor_mean": None, "xor_max": None,
                "log2_actions_after": None, "n_actions": 0}
    top = x.max()
    log2_after = float(top + np.log2(np.sum(2.0 ** (x - top))))
    return {"xor_mean": float(x.mean()), "xor_max": int(top),
            "log2_actions_after": log2_after, "n_actions": int(len(x))}


def _both(values, act):
    """`{"micro": mean over items, "macro": mean over the means of each action}`."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"micro": None, "macro": None}
    means = [values[act == a].mean() for a in np.unique(act)]
    return {"micro": float(values.mean()), "macro": float(np.mean(means))}


def _stern(tp, fp, fn, act):
    """Stern precision and recall from the sums, and the mean over actions."""
    p, r = stern_pr(int(tp.sum()), int(fp.sum()), int(fn.sum()))
    per = [stern_pr(int(tp[act == a].sum()), int(fp[act == a].sum()),
                    int(fn[act == a].sum())) for a in np.unique(act)]
    vacuous = sum(1 for a in np.unique(act)
                  if tp[act == a].sum() + fp[act == a].sum() == 0
                  and tp[act == a].sum() + fn[act == a].sum() == 0)
    return {"precision": {"micro": p, "macro": float(np.mean([q[0] for q in per]))},
            "recall": {"micro": r, "macro": float(np.mean([q[1] for q in per]))},
            "vacuous_actions": int(vacuous)}


def _scores(z0, z1, z_hat, act, candidates):
    """Every number of one prediction on the known test transitions."""
    if len(z0) == 0:
        return None
    tp, fp, fn = effect_counts(z0, z1, z_hat)
    rk = ranks(z_hat, z1, candidates)
    return {"bit_error": _both(np.abs(z_hat.astype(int) - z1).mean(axis=1), act),
            "exact": _both((z_hat == z1).all(axis=1), act),
            "hits1": _both(rk == 1, act),
            "mrr": _both(1.0 / rk, act),
            "stern": _stern(tp, fp, fn, act)}


def evaluate(latents, frame_ids, labels, split, unit, rule,
             test_splits=("test",)):
    """Every number of spec 5.1 for one source, one unit and one rule.

    `split` holds the split of each row. Effects fit on the train rows. The
    function scores the model and the no-change prediction on the test
    rows. The keys
    are `model`, `no_change`, `state_difference`, `applicability_recall`,
    `xor` and `counts`. `counts` holds `rows_without_label`, the rows of
    `labels` that hold the empty string.
    """
    z = np.asarray(latents).astype(np.int8)
    pre, suc, act = TRANSITIONS[unit](frame_ids, labels)
    train = split[pre] == "train"
    test = np.isin(split[pre], test_splits)
    effects = learn_effects(z[pre[train]], z[suc[train]], act[train], rule)
    z0, z1, a = z[pre[test]], z[suc[test]], act[test]
    z_hat, known = predict(z0, a, effects)
    test_rows = np.isin(split, test_splits)
    candidates = np.unique(z[test_rows], axis=0)
    k0, k1, kh, ka = z0[known], z1[known], z_hat[known], a[known]
    train_counts = np.array([e[3] for e in effects.values()])
    return {
        "model": _scores(k0, k1, kh, ka, candidates),
        "no_change": _scores(k0, k1, k0, ka, candidates),
        "state_difference": _both(np.abs(k0.astype(int) - k1).mean(axis=1), ka),
        "applicability_recall": _both(applicable(k0, ka, effects), ka),
        "xor": xor_summary(effects),
        "counts": {
            "train_transitions": int(train.sum()),
            "test_transitions": int(test.sum()),
            "test_known": int(known.sum()),
            "rows_without_label": int((np.asarray(labels) == "").sum()),
            "labels_without_train": int(len(set(a[~known]))),
            "test_without_train": int((~known).sum()),
            "actions_1_train": int((train_counts == 1).sum()),
            "actions_2_to_4_train": int(((train_counts >= 2) & (train_counts <= 4)).sum()),
            "actions_5_or_more_train": int((train_counts >= 5).sum()),
        },
    }
