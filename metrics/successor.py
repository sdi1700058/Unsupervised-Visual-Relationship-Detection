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
    keeps a bit in ADD only if every post-state holds it, and in DEL only if
    no post-state holds it. `pre` holds 1 or 0 where every pre-state agrees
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
