"""The scores of the triplet evaluation that need no names (choice c).

Section 3.4 of `workbench/notes/plans/2026-10-30-evaluation-design.md`. A row
is one frame and one ordered pair of two different slots. `C[i, p]` is True
when predicate p is on in row i, and `L[i, v]` when true name v holds there.
Rows with no true name are left out, as in Marcheggiani and Titov 2016.

numpy, scikit-learn 0.24.2 and the standard library, Python 3.6.
"""

import numpy as np

from metrics.relation_match import clean, coverage_weighted_score, \
    mean_matched_similarity


def _kept(C, L):
    C, L = np.asarray(C, dtype=bool), np.asarray(L, dtype=bool)
    keep = L.any(axis=1)
    return C[keep], L[keep]


def bcubed_extended(C, L, chunk=2000):
    """Extended B-cubed precision, recall and F1 (Amigo et al. 2009).

    For two rows e and e', the multiplicity precision is min(shared
    clusters, shared names) divided by the shared clusters. The precision of
    e is its mean over the rows e' that share a cluster with e, e itself
    included. The recall uses the shared names in the same way. A row with
    no cluster has no precision and counts in the recall only.
    """
    C, L = _kept(C, L)
    if not len(C):
        return {"precision": None, "recall": None, "f1": None, "rows": 0}
    keys = np.hstack([C, L]).astype(np.uint8)
    uniq, w = np.unique(keys, axis=0, return_counts=True)
    c = uniq[:, :C.shape[1]].astype(np.float64)
    l = uniq[:, C.shape[1]:].astype(np.float64)
    w = w.astype(np.float64)
    prec = np.full(len(uniq), np.nan)
    rec = np.full(len(uniq), np.nan)
    for s in range(0, len(uniq), chunk):
        cc = c[s:s + chunk].dot(c.T)
        ll = l[s:s + chunk].dot(l.T)
        m = np.minimum(cc, ll)
        has_c, has_l = cc > 0, ll > 0
        mp = np.where(has_c, m / np.where(has_c, cc, 1.0), 0.0)
        mr = np.where(has_l, m / np.where(has_l, ll, 1.0), 0.0)
        wp = (has_c * w[None, :]).sum(axis=1)
        wr = (has_l * w[None, :]).sum(axis=1)
        ok_p, ok_r = wp > 0, wr > 0
        prec[s:s + chunk][ok_p] = (mp * w[None, :]).sum(axis=1)[ok_p] / wp[ok_p]
        rec[s:s + chunk][ok_r] = (mr * w[None, :]).sum(axis=1)[ok_r] / wr[ok_r]
    has = ~np.isnan(prec)
    p = float((prec[has] * w[has]).sum() / w[has].sum()) if has.any() else None
    r = float((rec * w).sum() / w.sum())
    f1 = None if p is None or p + r == 0 else 2 * p * r / (p + r)
    return {"precision": p, "recall": r, "f1": f1, "rows": int(w.sum())}


def vmeasure_ari(C, L):
    """V-measure and the adjusted Rand index (Simon et al. 2019, scikit-learn)
    on the rows with exactly one predicate on and exactly one true name."""
    from sklearn.metrics import adjusted_rand_score, v_measure_score
    C, L = _kept(C, L)
    keep = (C.sum(axis=1) == 1) & (L.sum(axis=1) == 1)
    if keep.sum() < 2:
        return {"v_measure": None, "ari": None, "rows": int(keep.sum())}
    pred, true = C[keep].argmax(axis=1), L[keep].argmax(axis=1)
    return {"v_measure": float(v_measure_score(true, pred)),
            "ari": float(adjusted_rand_score(true, pred)),
            "rows": int(keep.sum())}


def cpr_pcpr(C, L):
    """Clustering precision and penalised clustering precision.

    Hassanzadeh et al. 2009, section 3.2. CPr of a cluster is the share of
    its ordered pairs of two different rows that share a true name. CPr is
    the mean over the clusters with 2 or more rows. With k true names and k'
    clusters, PCPr is CPr times k/k' when k < k', else CPr times k'/k.
    """
    C, L = _kept(C, L)
    vals = []
    for i in range(C.shape[1]):
        rows = L[C[:, i]]
        n = len(rows)
        if n < 2:
            continue
        sig, cnt = np.unique(rows.astype(np.uint8), axis=0, return_counts=True)
        share = sig.astype(np.float64).dot(sig.T.astype(np.float64)) > 0
        same = float((cnt[:, None] * cnt[None, :] * share).sum() - n)
        vals.append(same / float(n * (n - 1)))
    k, kp = int(L.any(axis=0).sum()), int(C.any(axis=0).sum())
    cpr = float(np.mean(vals)) if vals else None
    if cpr is None or k == 0 or kp == 0:
        pcpr = None
    else:
        pcpr = cpr * k / kp if k < kp else cpr * kp / k
    return {"cpr": cpr, "pcpr": pcpr, "k_true": k, "k_clusters": kp}


def frame_matching(docs, export, clips):
    """The 15/09 matching of the supervisors on each frame, with the fixes.

    The estimated relations of a frame are the ordered track pairs with any
    predicate on. The true ones are the track pairs of the true relations
    at that frame. `relation_match.clean` keeps each pair once and drops
    self-pairs. Both scores are averaged over the frames with a true pair.
    """
    from metrics.triplet_eval import _boxes_per_frame, relation_counts, \
        track_of_slot
    P, N = export["P"], export["N"]
    mean_sim, coverage = [], []
    for clip in clips:
        doc, rows = docs[clip], export["clips"][clip]
        track = track_of_slot(doc, N)
        counts = relation_counts(rows["latents"], rows["bindings"], P, N)
        truth = {}
        for rel in doc.get("relation_instances", []):
            for t in range(int(rel["begin_fid"]), int(rel["end_fid"])):
                truth.setdefault(t, []).append((rel["subject_tid"],
                                                rel["object_tid"]))
        for i, t in enumerate(rows["frames"]):
            true = clean(truth.get(int(t), []))
            if not true:
                continue
            est = clean([(track[a], track[b]) for a in track for b in track
                         if a != b and counts[i, a, b].sum() > 0])
            mean_sim.append(mean_matched_similarity(est, true))
            coverage.append(coverage_weighted_score(est, true))
    if not coverage:
        return {"frames": 0, "mean_matched_similarity": None,
                "coverage_weighted_score": None}
    return {"frames": len(coverage),
            "mean_matched_similarity": float(np.mean(mean_sim)),
            "coverage_weighted_score": float(np.mean(coverage))}
