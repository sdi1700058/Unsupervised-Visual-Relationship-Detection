"""The naming checks of the triplet evaluation.

Section 3.2 of `workbench/notes/plans/2026-10-30-evaluation-design.md`. The
rows are those of `metrics/triplet_eval.py probe_rows`: one frame and one
ordered pair of two different slots. `X` holds the relation counts of the P
predicates and `Y` the true names. A predicate is on in a row when its count
is above 0.

numpy and the standard library, Python 3.6.
"""

import numpy as np


def true_name_direction(X, Y):
    """`(pred_of_name, coverage)`: for each true name, the predicate that
    covers the largest share of its rows (Hassanzadeh et al. 2009, 3.2).

    A name with no row, or with no predicate on its rows, gets -1."""
    on = (np.asarray(X) > 0).astype(np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    together = on.T.dot(Y)
    size = Y.sum(axis=0)
    pred = np.full(Y.shape[1], -1, dtype=int)
    cover = np.zeros(Y.shape[1])
    for v in range(Y.shape[1]):
        if size[v] > 0 and together[:, v].max() > 0:
            pred[v] = int(np.argmax(together[:, v]))
            cover[v] = together[pred[v], v] / size[v]
    return pred, cover


def name_scores(X, Y, pred_of_name):
    """Precision, recall and F1 of each true name, and their weighted means.

    Name v holds on the rows g, and its predicate holds on the rows c. The
    precision is the share of c in g, and the recall is the share of g in c.
    The weights are the sizes of g (Hassanzadeh et al. 2009, section 3.2). A
    name with no predicate scores 0. The overall F1 is the harmonic mean of
    the means.
    """
    on = np.asarray(X) > 0
    Y = np.asarray(Y) > 0
    per, sizes = {}, []
    for v in range(Y.shape[1]):
        g = Y[:, v]
        if not g.any():
            continue
        p = int(pred_of_name[v])
        if p < 0:
            pr = re = 0.0
        else:
            c = on[:, p]
            both = float((c & g).sum())
            pr = both / c.sum() if c.any() else 0.0
            re = both / g.sum()
        f1 = 2 * pr * re / (pr + re) if pr + re else 0.0
        per[v] = [pr, re, f1]
        sizes.append((v, float(g.sum())))
    total = sum(s for _v, s in sizes)
    if not total:
        return {"per_name": {}, "precision": None, "recall": None, "f1": None}
    pr = sum(s * per[v][0] for v, s in sizes) / total
    re = sum(s * per[v][1] for v, s in sizes) / total
    f1 = 2 * pr * re / (pr + re) if pr + re else 0.0
    return {"per_name": per, "precision": pr, "recall": re, "f1": f1}


def lift(X, Y, names):
    """For each named predicate: the rate of its name where it is on, divided
    by the rate of its name on all rows. A value above 1 beats chance."""
    on = np.asarray(X) > 0
    Y = np.asarray(Y) > 0
    out = np.full(len(names), np.nan)
    for p, v in enumerate(names):
        if v < 0 or not on[:, p].any() or not Y[:, v].any():
            continue
        out[p] = Y[on[:, p], v].mean() / Y[:, v].mean()
    return out


def shuffle_test(X, Y, clips, names, n=1000, seed=0, q=95, refit=True):
    """`{p: {"real", "threshold", "passed"}}` for each named predicate.

    `real` is the share of the rows of p that hold its name. The test
    shuffles the rows of X inside each clip `n` times. With `refit`, each
    shuffle names p again by the argmax over the names, as the M-1 map
    does. The null share of p is then the largest share of any name on the
    rows of p. `threshold` is the q-th percentile of the null shares, and a
    name passes above it. Without `refit`, the null keeps the name of p.
    """
    on = np.asarray(X) > 0
    Yb = np.asarray(Y) > 0
    Yf = Yb.astype(np.float64)
    clips = np.asarray(clips)
    groups = [np.where(clips == c)[0] for c in np.unique(clips)]
    named = [p for p, v in enumerate(names) if v >= 0 and on[:, p].any()]
    sizes = on[:, named].sum(axis=0).astype(np.float64)

    def agree(o):
        return np.array([(o[:, p] & Yb[:, names[p]]).sum() / float(o[:, p].sum())
                         for p in named])

    def best(o):
        together = o[:, named].T.astype(np.float64).dot(Yf)
        return together.max(axis=1) / sizes

    real = agree(on)
    rng = np.random.RandomState(seed)
    null = np.empty((n, len(named)))
    perm = np.arange(len(on))
    for k in range(n):
        for g in groups:
            perm[g] = rng.permutation(g)
        null[k] = best(on[perm]) if refit else agree(on[perm])
    out = {}
    for j, p in enumerate(named):
        thr = float(np.percentile(null[:, j], q))
        out[int(p)] = {"real": float(real[j]), "threshold": thr,
                       "passed": bool(real[j] > thr)}
    return out


def stability(X, Y, clips, fit, seed=0):
    """The share of predicates that keep their name in two halves of the clips.

    The clips split into two halves at random, with `seed`. `fit` maps
    `(X, Y)` to `(names, agreement)`, for example `triplet_eval.one_to_one`.
    """
    X, Y, clips = np.asarray(X), np.asarray(Y), np.asarray(clips)
    order = np.random.RandomState(seed).permutation(np.unique(clips))
    half = set(order[:len(order) // 2].tolist())
    a = np.array([c in half for c in clips.tolist()])
    na, _ = fit(X[a], Y[a])
    nb, _ = fit(X[~a], Y[~a])
    both = [p for p in range(len(na)) if na[p] >= 0 and nb[p] >= 0]
    if not both:
        return {"named_in_both": 0, "same": None}
    same = sum(1 for p in both if na[p] == nb[p])
    return {"named_in_both": len(both), "same": same / float(len(both))}
