#!/usr/bin/env python3
"""Frame-level helpers that the ivtmetrics, relation matching and ridge AP
scores share.

Triplet mAP scores instances, and these scores use frames. The helpers load
a rung, list the clips of a clip set, pair the frames of the export with the
truth, and compute the AP of scikit-learn 0.24.2 without scikit-learn.

numpy and the standard library, Python 3.6.
"""

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from metrics import triplet_eval as te          # noqa: E402
from metrics.sources import CLIP_SPLITS         # noqa: E402

CLIPSETS = te.CLIPSETS


def load_rung(spec):
    """`{"name", "split", "export", "docs"}` of one rung, from a
    `triplet_eval.dataset_spec`. Stops when the export and split clips
    differ."""
    split = te.read_split(spec["split"])
    export = te.read_export(spec["export"])
    clips = split["train"] + split["val"] + split["test"]
    if set(export["clips"]) != set(clips):
        raise SystemExit("%s: the export clips and the split clips differ"
                         % spec["name"])
    docs = {}
    for clip in clips:
        with open(os.path.join(spec["truth"], clip + ".json")) as f:
            docs[clip] = json.load(f)
    return {"name": spec["name"], "split": split, "export": export,
            "docs": docs}


def members(split, clipset):
    """The clips of `test` (the headline row), `testval` (the second row)
    or `val` (the validation clips only, for a grid search and a choice)."""
    if clipset not in CLIP_SPLITS:
        raise ValueError("unknown clip set %r" % (clipset,))
    return te.clipset_members(split, clipset)


def clip_frames(doc, clip):
    """`[(t, row)]`: each frame t of the export and its row, in frame order.
    A frame past the end of the truth is left out."""
    n_frames = len(doc.get("trajectories", []))
    return [(int(t), i) for i, t in enumerate(clip["frames"])
            if int(t) < n_frames]


def frame_truth(doc):
    """`{t: [(subject tid, object tid, triplet)]}`: what holds at frame t,
    from `triplet_eval.relation_instances`. `end_fid` is exclusive."""
    out = defaultdict(list)
    for inst in te.relation_instances(doc):
        for t in range(inst["duration"][0], inst["duration"][1]):
            out[t].append((inst["subject_tid"], inst["object_tid"],
                           tuple(inst["triplet"])))
    return dict(out)


def average_precision(y_true, scores):
    """The AP of one column, by the rule of scikit-learn 0.24.2.

    Equal scores form one group, and the AP is the sum of (R_k - R_(k-1)) *
    P_k at the group ends, with no interpolation. No positive gives NaN.
    """
    positive = np.asarray(y_true).reshape(-1) > 0
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(positive.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    score, positive = score[order], positive[order]
    ends = np.r_[np.nonzero(np.diff(score))[0], len(score) - 1]
    tps = np.cumsum(positive)[ends].astype(np.float64)
    precision = tps / (ends + 1.0)
    recall = tps / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def mean_skip_nan(values):
    """The mean of the values that are not NaN, and NaN when none is left."""
    kept = [float(v) for v in values if not math.isnan(float(v))]
    return float(np.mean(kept)) if kept else float("nan")


def jsonable(value):
    """Plain JSON types: NaN and inf become None, a tuple a list."""
    if isinstance(value, dict):
        return dict((str(k), jsonable(v)) for k, v in value.items())
    if isinstance(value, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value
