"""The scores of the triplet evaluation that need no names (choice c).

A row is one frame and one ordered pair of two different slots.
`clusters[i, p]` is True when predicate p is on in row i, and `labels[i, v]`
when true name v holds there. `counts[i, p]` is the relation count. Rows with
no true name are left out, as in Marcheggiani and Titov 2016.

numpy, scikit-learn 0.24.2 and the standard library, Python 3.6.
"""

import numpy as np

from metrics.relation_match import coverage_weighted_score, \
    mean_matched_similarity


def _kept(clusters, labels):
    """The rows with at least one true name."""
    clusters = np.asarray(clusters, dtype=bool)
    labels = np.asarray(labels, dtype=bool)
    keep = labels.any(axis=1)
    return clusters[keep], labels[keep]


def bcubed_extended(clusters, labels, chunk=2000):
    """Extended B-cubed precision, recall and F1 (Amigo et al. 2009).

    A row with no cluster has no precision and counts in the recall only.
    """
    C, L = _kept(clusters, labels)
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


def vmeasure_ari(counts, labels):
    """V-measure and the adjusted Rand index (Simon et al. 2019, scikit-learn).

    The rows have one true name and a predicate on. The cluster of a row is
    its predicate with the largest count, and a tie goes to the lowest index.
    """
    from sklearn.metrics import adjusted_rand_score, v_measure_score
    X = np.asarray(counts, dtype=np.float64)
    L = np.asarray(labels, dtype=bool)
    one_name = L.sum(axis=1) == 1
    on = X > 0
    keep = one_name & on.any(axis=1)
    strict = int((one_name & (on.sum(axis=1) == 1)).sum())
    if keep.sum() < 2:
        return {"v_measure": None, "ari": None, "rows": int(keep.sum()),
                "strict_rows": strict}
    pred, true = X[keep].argmax(axis=1), L[keep].argmax(axis=1)
    return {"v_measure": float(v_measure_score(true, pred)),
            "ari": float(adjusted_rand_score(true, pred)),
            "rows": int(keep.sum()), "strict_rows": strict}


def cpr_pcpr(clusters, labels):
    """Clustering precision CPr and penalised CPr (Hassanzadeh et al. 2009).

    With k true names and k' clusters, PCPr is CPr times
    min(k, k') / max(k, k').
    """
    C, L = _kept(clusters, labels)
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


def _once(triples):
    """Each triple once, in the first order of the list."""
    out, seen = [], set()
    for triple in triples:
        if triple not in seen:
            seen.add(triple)
            out.append(triple)
    return out


def _scores(est, true):
    """Both scores of one frame. The similarity uses the two tracks only."""
    est_pairs = [(s, o) for _p, s, o in est]
    true_pairs = [(s, o) for _p, s, o in true]
    return (mean_matched_similarity(est_pairs, true_pairs),
            coverage_weighted_score(est_pairs, true_pairs))


def frame_matching(docs, export, clips):
    """The relation matching of the supervisors (2026-09-15) on each frame.

    A relation is a triple (p, subject track, object track), counted once.
    The flood turns on every predicate on every boxed pair. Each score is
    the mean over the frames with a true relation.
    """
    from metrics.triplet_eval import _boxes_per_frame, relation_counts, \
        relation_instances, track_of_slot
    P, N = export["P"], export["N"]
    got = dict((k, []) for k in ("mean", "cover", "flood_mean",
                                 "flood_cover"))
    for clip in clips:
        doc, rows = docs[clip], export["clips"][clip]
        track = track_of_slot(doc, N)
        boxes = _boxes_per_frame(doc)
        counts = relation_counts(rows["latents"], rows["bindings"], P, N)
        truth = {}
        for inst in relation_instances(doc):
            s, o = inst["subject_tid"], inst["object_tid"]
            if s == o:
                continue
            for t in range(inst["duration"][0], inst["duration"][1]):
                truth.setdefault(t, []).append((inst["triplet"][1], s, o))
        for i, t in enumerate(rows["frames"]):
            true = _once(truth.get(int(t), []))
            if not true:
                continue
            boxed = [a for a in sorted(track) if int(t) < len(boxes)
                     and track[a] in boxes[int(t)]]
            pairs = [(a, b) for a in boxed for b in boxed if a != b]
            est = _once([(int(p), track[a], track[b]) for a, b in pairs
                         for p in np.nonzero(counts[i, a, b] > 0)[0]])
            flood = _once([(p, track[a], track[b]) for a, b in pairs
                           for p in range(P)])
            mean, cover = _scores(est, true)
            flood_mean, flood_cover = _scores(flood, true)
            got["mean"].append(mean)
            got["cover"].append(cover)
            got["flood_mean"].append(flood_mean)
            got["flood_cover"].append(flood_cover)
    if not got["cover"]:
        return {"frames": 0, "mean_matched_similarity": None,
                "coverage_weighted_score": None,
                "flood_mean_matched_similarity": None,
                "flood_coverage_weighted_score": None}
    return {"frames": len(got["cover"]),
            "mean_matched_similarity": float(np.mean(got["mean"])),
            "coverage_weighted_score": float(np.mean(got["cover"])),
            "flood_mean_matched_similarity": float(np.mean(got["flood_mean"])),
            "flood_coverage_weighted_score": float(np.mean(got["flood_cover"]))}
