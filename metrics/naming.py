"""The naming checks of the triplet evaluation.

A row is one frame and one ordered pair of two different slots, as in
`triplet_eval.probe_rows`. `counts[i, p]` is the relation count of predicate p
in row i, and `truth[i, v]` marks the true name v. A predicate is on in a row
when its count is above 0. The scores follow Hassanzadeh et al. 2009.

numpy and the standard library, Python 3.6.
"""

import numpy as np


def true_name_direction(counts, truth):
    """`(pred_of_name, coverage)`: for each true name, the predicate that
    covers the largest share of its rows. A name with no such predicate gets -1."""
    on = (np.asarray(counts) > 0).astype(np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    together = on.T.dot(truth)
    size = truth.sum(axis=0)
    pred = np.full(truth.shape[1], -1, dtype=int)
    cover = np.zeros(truth.shape[1])
    for name in range(truth.shape[1]):
        if size[name] > 0 and together[:, name].max() > 0:
            pred[name] = int(np.argmax(together[:, name]))
            cover[name] = together[pred[name], name] / size[name]
    return pred, cover


def name_scores(counts, truth, pred_of_name):
    """Precision, recall and F1 of each true name, and their means weighted by
    the name sizes. A name with no predicate scores 0."""
    on = np.asarray(counts) > 0
    truth = np.asarray(truth) > 0
    per, sizes = {}, []
    for name in range(truth.shape[1]):
        name_rows = truth[:, name]
        if not name_rows.any():
            continue
        pred = int(pred_of_name[name])
        if pred < 0:
            pr = re = 0.0
        else:
            pred_rows = on[:, pred]
            both = float((pred_rows & name_rows).sum())
            pr = both / pred_rows.sum() if pred_rows.any() else 0.0
            re = both / name_rows.sum()
        f1 = 2 * pr * re / (pr + re) if pr + re else 0.0
        per[name] = [pr, re, f1]
        sizes.append((name, float(name_rows.sum())))
    total = sum(size for _name, size in sizes)
    if not total:
        return {"per_name": {}, "precision": None, "recall": None, "f1": None}
    pr = sum(size * per[name][0] for name, size in sizes) / total
    re = sum(size * per[name][1] for name, size in sizes) / total
    f1 = 2 * pr * re / (pr + re) if pr + re else 0.0
    return {"per_name": per, "precision": pr, "recall": re, "f1": f1}


def lift(counts, truth, names):
    """For each named predicate: the rate of its name where it is on, divided
    by the rate of its name on all rows. A value above 1 beats chance."""
    on = np.asarray(counts) > 0
    truth = np.asarray(truth) > 0
    out = np.full(len(names), np.nan)
    for pred, name in enumerate(names):
        if name < 0 or not on[:, pred].any() or not truth[:, name].any():
            continue
        out[pred] = truth[on[:, pred], name].mean() / truth[:, name].mean()
    return out


def shuffle_test(counts, truth, clips, names, n=1000, seed=0, q=95,
                 refit=True):
    """`{p: {"real", "threshold", "passed"}}` for each named predicate.

    The test shuffles the rows inside each clip `n` times. With `refit`, each
    shuffle names p again by argmax, as the M-1 map does. A name passes above
    the q-th percentile of the null shares.
    """
    on = np.asarray(counts) > 0
    truth_bool = np.asarray(truth) > 0
    truth_float = truth_bool.astype(np.float64)
    clips = np.asarray(clips)
    groups = [np.where(clips == clip)[0] for clip in np.unique(clips)]
    named = [p for p, name in enumerate(names) if name >= 0 and on[:, p].any()]
    sizes = on[:, named].sum(axis=0).astype(np.float64)

    def agree(on_rows):
        return np.array([(on_rows[:, p] & truth_bool[:, names[p]]).sum()
                         / float(on_rows[:, p].sum()) for p in named])

    def best(on_rows):
        together = on_rows[:, named].T.astype(np.float64).dot(truth_float)
        return together.max(axis=1) / sizes

    real = agree(on)
    rng = np.random.RandomState(seed)
    null = np.empty((n, len(named)))
    perm = np.arange(len(on))
    for k in range(n):
        for group in groups:
            perm[group] = rng.permutation(group)
        null[k] = best(on[perm]) if refit else agree(on[perm])
    out = {}
    for j, p in enumerate(named):
        thr = float(np.percentile(null[:, j], q))
        out[int(p)] = {"real": float(real[j]), "threshold": thr,
                       "passed": bool(real[j] > thr)}
    return out


def stability(counts, truth, clips, fit, seed=0):
    """The share of predicates that keep their name in two random halves of
    the clips. `fit` maps `(counts, truth)` to `(names, agreement)`."""
    counts, truth = np.asarray(counts), np.asarray(truth)
    clips = np.asarray(clips)
    order = np.random.RandomState(seed).permutation(np.unique(clips))
    half = set(order[:len(order) // 2].tolist())
    in_half = np.array([clip in half for clip in clips.tolist()])
    names_a, _ = fit(counts[in_half], truth[in_half])
    names_b, _ = fit(counts[~in_half], truth[~in_half])
    both = [p for p in range(len(names_a))
            if names_a[p] >= 0 and names_b[p] >= 0]
    if not both:
        return {"named_in_both": 0, "same": None}
    same = sum(1 for p in both if names_a[p] == names_b[p])
    return {"named_in_both": len(both), "same": same / float(len(both))}
