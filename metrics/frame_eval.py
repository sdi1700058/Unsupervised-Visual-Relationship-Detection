#!/usr/bin/env python3
"""Frame-level parts that the three addendum metrics share.

The addendum (`workbench/.audit-work/triplet/addendum-spec.md`) adds
ivtmetrics, relation matching and the ridge AP. Each one reuses the triplet
module, `metrics/triplet_eval.py`: `read_split`, `read_export`,
`relation_instances`, `track_of_slot` and `_boxes_per_frame`. Triplet mAP
scores instances. These three score frames, so they share the few parts
below, which `triplet_eval.py` does not have.

- `load_rung(spec)`: the split, the export and the truth documents of a rung.
- `members(split, clipset)`: the clips of the clip set `test` or `testval`.
- `clip_frames(doc, clip)`: the frames of a clip that the export and the
  truth both hold, with their export rows.
- `frame_truth(doc)`: the true relations of each frame.
- `average_precision(y_true, scores)`: the AP rule of scikit-learn 0.24.2.
- `mean_skip_nan(values)` and `jsonable(value)`.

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

CLIPSETS = te.CLIPSETS


def load_rung(spec):
    """`{"name", "split", "export", "docs"}` of one rung.

    `spec` is a spec of `triplet_eval.dataset_spec`. The run stops when the
    clips of the export differ from the clips of the split, as
    `triplet_eval.run_dataset` stops.
    """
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
    """The clips of `test` (the headline row) or `testval` (the second row)."""
    if clipset == "test":
        return list(split["test"])
    if clipset == "testval":
        return list(split["test"]) + list(split["val"])
    raise ValueError("unknown clip set %r" % (clipset,))


def clip_frames(doc, clip):
    """`[(t, row)]`: each frame t of the export and its row, in frame order.

    A frame past the end of the truth is left out, as
    `triplet_eval.probe_rows` leaves it out.
    """
    n = len(doc.get("trajectories", []))
    return [(int(t), i) for i, t in enumerate(clip["frames"]) if int(t) < n]


def frame_truth(doc):
    """`{t: [(subject tid, object tid, triplet)]}`: what holds at frame t.

    The instances come from `triplet_eval.relation_instances`, so an
    instance with a missing box drops here as it drops for triplet mAP.
    `end_fid` is exclusive. A frame with no true relation has no key.
    """
    out = defaultdict(list)
    for inst in te.relation_instances(doc):
        for t in range(inst["duration"][0], inst["duration"][1]):
            out[t].append((inst["subject_tid"], inst["object_tid"],
                           tuple(inst["triplet"])))
    return dict(out)


def average_precision(y_true, scores):
    """The AP of one column, by the rule of scikit-learn 0.24.2.

    `average_precision_score` sorts the scores from high to low and puts
    equal scores into one group. At the end of each group k it takes the
    precision P_k and the recall R_k, and returns the sum of
    (R_k - R_(k-1)) * P_k, with no interpolation. Without ties this is the
    mean precision at each positive. With ties it is not: one positive and
    one negative with the same score give 0.5, not 1.0. A column with no
    positive gives NaN, as scikit-learn 0.24.2 gives (measured 2026-10-25).
    """
    y = np.asarray(y_true).reshape(-1) > 0
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    ends = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[ends].astype(np.float64)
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
