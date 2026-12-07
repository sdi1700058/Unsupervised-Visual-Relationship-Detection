#!/usr/bin/env python3
"""Triplet mAP of the four rungs, scored by the official VidVRD evaluator.

The predictors use the true box tracks: `perfect`, `frequency`, and the
`ROUTES` that name the FOSAE relations. Method: Shang et al. 2017, with the
evaluator of NExTplusplus/VidVRD-helper at commit b556513.
Each run scores three clip sets (`CLIPSETS`): test, testval and val. Use the
val rows for a grid search and for the choice of a parameter, and the test
rows for the final table.

    .venv-local/bin/python metrics/triplet_eval.py --dataset se \\
        --out workbench/eval/triplet/<date>

numpy and the standard library, Python 3.6. matplotlib only for --figures.
"""

import argparse
import contextlib
import datetime
import importlib
import io
import json
import os
import subprocess
import sys
import types
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from metrics.predicate_probe import ridge_probe_multi   # noqa: E402
from metrics.sources import CLIP_SPLITS                  # noqa: E402
from planner.relation_oracle import slot_of_tid          # noqa: E402

EVAL_SRC = os.path.join(ROOT, "data", "deps", "eval-src")
OFFICIAL = {
    "repo": "NExTplusplus/VidVRD-helper",
    "dir": "NExTplusplus_VidVRD-helper",
    "module": "video_relation_detection",
    "commit": "b556513ba4b1a0d46301bc1eda0546cceef2716c",
}
CROSSCHECK = {
    "repo": "xdshang/VidVRD-helper",
    "dir": "xdshang_VidVRD-helper",
    "module": "visual_relation_detection",
    "commit": "1b4de175ce6e7a103d5feaae66b68d32a306a877",
}

# The default latent exports and the training runs that hold their splits.
EXPORTS = os.path.join("workbench", "eval", "exports", "2026-10-11")
RUNS = os.path.join("out", "learnability", "zs0", "rep2", "video", "vidvrd")
# dataset: (export file, truth folder).
DATASETS = {
    "se": ("se_latents.npz",
           "data/video/something_else/vidvrd_format/annotations"),
    "kit": ("kit_latents.npz",
            "data/video/kit_bimanual/vidvrd_format_3d/annotations_roles"),
    "havid": ("havid_latents.npz",
              "data/video/ha_vid/vidvrd_format/annotations_roles"),
    "vidvrd": ("vidvrd_latents.npz", "data/video/vidvrd/annotations/train"),
}
# With a learned export, VidVRD uses the official clips.
OFFICIAL_TRUTH = {"vidvrd": "data/video/vidvrd/official/annotations"}
LADDER = ("se", "kit", "havid", "vidvrd")   # the four rungs, in order
LABELS = {"se": "SE", "kit": "KIT", "havid": "HAV", "vidvrd": "VRD"}
# The ways to name the FOSAE relations. m1 is the many-to-one map (Johnson
# 2007): m1_cv fits it on the train clips, m1_fit on the test clips (on the
# val clips for the clip set val).
# fosae_names keeps the names pred_<p>. These strings are JSON keys.
ROUTES = ("ridge", "m1_cv", "m1_fit", "one_to_one", "jaccard_1to1",
          "fosae_names")
PREDICTORS = ("perfect", "frequency") + ROUTES
# The clip sets of the rows: the test clips, the test plus validation clips,
# and the validation clips only. A grid search and the choice of a parameter
# use val. The final table uses test. Every fit stays on the train clips,
# except m1_fit (see `readout_scores`).
CLIPSETS = ("test", "testval", "val")
TOP_K = 10           # predicates of each pair in the frequency predictor
TOP_RETURNS = 200    # the official cut: predictions kept for each clip
RIDGE_ALPHA = 1.0
CANVAS_W, CANVAS_H = 300, 200   # the canvas of the bake, in pixels
PUBLISHED = (("VidVRD 2017", 8.58), ("VrdONE 2024", 31.33),
             ("VrdONE oracle", 43.15))


# the evaluator

def install_tqdm_stub():
    """Put a do-nothing `tqdm` into `sys.modules` when the package is absent.
    The evaluator uses it only for a progress bar. True when the stub goes
    in."""
    try:
        import tqdm  # noqa: F401
        return False
    except ImportError:
        stub = types.ModuleType("tqdm")
        stub.tqdm = lambda iterable=None, *args, **kwargs: iterable
        sys.modules["tqdm"] = stub
        return True


def load_evaluator(spec, eval_src=EVAL_SRC):
    """The `evaluate` function of one clone, imported without `__init__.py`.

    Both clones call their package `evaluation`, so each gets its own alias.
    No byte code goes into the clone.
    """
    folder = os.path.join(eval_src, spec["dir"], "evaluation")
    if not os.path.isfile(os.path.join(folder, spec["module"] + ".py")):
        raise SystemExit("no evaluator at %s" % folder)
    install_tqdm_stub()
    alias = "_triplet_eval_" + spec["dir"].replace("-", "_")
    if alias not in sys.modules:
        package = types.ModuleType(alias)
        package.__path__ = [folder]
        sys.modules[alias] = package
    before = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        module = importlib.import_module(alias + "." + spec["module"])
    finally:
        sys.dont_write_bytecode = before
    return module.evaluate


def clone_state(spec, eval_src=EVAL_SRC):
    """`{"commit": HEAD, "clean": True when no tracked file is modified}`.
    It uses `cwd`, not `git -C`, which the system git 1.8.3 does not have."""
    repo = os.path.join(eval_src, spec["dir"])
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo).decode().strip()
        changed = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "clean": None}
    return {"commit": head, "clean": changed == ""}


def pinned_evaluator(spec, eval_src=EVAL_SRC):
    """`(evaluate, record)` of one clone. A clone at another commit, or with
    a modified tracked file, stops the run."""
    state = clone_state(spec, eval_src)
    if state["commit"] != spec["commit"] or state["clean"] is not True:
        raise SystemExit("%s: expected commit %s and no modified file, "
                         "found %s" % (spec["repo"], spec["commit"], state))
    record = dict(spec)
    record.update(state)
    return load_evaluator(spec, eval_src), record


def score(evaluate, groundtruth, prediction, **kwargs):
    """The six numbers of one evaluator call. Its print goes nowhere."""
    with contextlib.redirect_stdout(io.StringIO()):
        mean_ap, recall, precision = evaluate(groundtruth, prediction,
                                              **kwargs)
    return {"mAP": float(mean_ap), "R@50": float(recall[50]),
            "R@100": float(recall[100]), "P@1": float(precision[1]),
            "P@5": float(precision[5]), "P@10": float(precision[10])}


def clip_aps(evaluate, groundtruth, prediction, **kwargs):
    """AP of each clip with truth: the evaluator's mAP on that clip alone."""
    return dict(
        (vid, score(evaluate, {vid: gt}, {vid: prediction.get(vid, [])},
                    **kwargs)["mAP"])
        for vid, gt in sorted(groundtruth.items()) if gt)


# truth, perfect and frequency predictors

def _boxes_per_frame(doc):
    """Frame index -> {tid: (xmin, ymin, xmax, ymax)}."""
    out = []
    for frame in doc.get("trajectories", []):
        row = {}
        for roi in (frame or []):
            b = roi["bbox"]
            row[roi["tid"]] = (b["xmin"], b["ymin"], b["xmax"], b["ymax"])
        out.append(row)
    return out


def relation_instances(doc):
    """True relation instances, as VidVRD-helper `Dataset.get_relation_insts`
    gives them (Copyright (c) 2017-2020 Xindi Shang, MIT, see THIRD_PARTY.md).
    An instance with a missing box on a frame of its interval drops."""
    category = dict((so["tid"], so["category"])
                    for so in doc.get("subject/objects", []))
    frames = _boxes_per_frame(doc)

    out = []
    for rel in doc.get("relation_instances", []):
        begin = int(rel["begin_fid"])
        end = int(rel["end_fid"])
        s_tid = rel["subject_tid"]
        o_tid = rel["object_tid"]
        if begin < 0 or end > len(frames) or end <= begin:
            continue
        window = frames[begin:end]
        if any(s_tid not in f or o_tid not in f for f in window):
            continue
        out.append({
            "triplet": (category[s_tid], rel["predicate"], category[o_tid]),
            "subject_tid": s_tid,
            "object_tid": o_tid,
            "duration": (begin, end),
            "sub_traj": [f[s_tid] for f in window],
            "obj_traj": [f[o_tid] for f in window],
        })
    return out


def tubelets(doc):
    """One tubelet per track: its category, its span and its boxes. The
    span is the longest run of consecutive frames with a box."""
    category = dict((so["tid"], so["category"])
                    for so in doc.get("subject/objects", []))
    frames = _boxes_per_frame(doc)

    runs = {}
    current = {}
    for f, row in enumerate(frames):
        for tid in list(current):
            if tid not in row:
                del current[tid]
        for tid in row:
            if tid not in current:
                current[tid] = f
            begin = current[tid]
            best = runs.get(tid)
            if best is None or (f + 1 - begin) > (best[1] - best[0]):
                runs[tid] = (begin, f + 1)

    out = []
    for tid in sorted(runs):
        if tid not in category:
            continue
        begin, end = runs[tid]
        out.append({
            "tid": tid,
            "category": category[tid],
            "duration": (begin, end),
            "traj": [frames[f][tid] for f in range(begin, end)],
        })
    return out


def perfect_predictions(gt_relations):
    """The ground truth returned as its own prediction, every score 1.0."""
    out = []
    for gt in gt_relations:
        pred = dict(gt)
        pred["score"] = 1.0
        out.append(pred)
    return out


class TripletPrior(object):
    """How often each `(subject, predicate, object)` occurs in a split. The
    frequency predictor uses it, with no pixel."""

    def __init__(self):
        self.by_pair = defaultdict(lambda: defaultdict(int))
        self.overall = defaultdict(int)
        self.n_videos = 0

    def count(self, doc):
        category = dict((so["tid"], so["category"])
                        for so in doc.get("subject/objects", []))
        self.n_videos += 1
        for rel in doc.get("relation_instances", []):
            s = category.get(rel["subject_tid"])
            o = category.get(rel["object_tid"])
            if s is None or o is None:
                continue
            self.by_pair[(s, o)][rel["predicate"]] += 1
            self.overall[rel["predicate"]] += 1

    def top(self, subject, obj, k):
        """The k most frequent predicates of a category pair. An unseen pair
        uses the frequency over all pairs."""
        counts = self.by_pair.get((subject, obj)) or self.overall
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]


def frequency_predictions(doc, prior, top_k=10, max_per_video=200):
    """The frequency prior on each ordered pair of true tubelets, over the
    span that the two share. The order of ties is fixed, so the mAP repeats."""
    tubs = tubelets(doc)
    out = []
    for sub in tubs:
        for obj in tubs:
            if sub["tid"] == obj["tid"]:
                continue
            begin = max(sub["duration"][0], obj["duration"][0])
            end = min(sub["duration"][1], obj["duration"][1])
            if end <= begin:
                continue
            s_off = begin - sub["duration"][0]
            o_off = begin - obj["duration"][0]
            n = end - begin
            for predicate, count in prior.top(sub["category"],
                                              obj["category"], top_k):
                out.append({
                    "triplet": (sub["category"], predicate, obj["category"]),
                    "duration": (begin, end),
                    "sub_traj": sub["traj"][s_off:s_off + n],
                    "obj_traj": obj["traj"][o_off:o_off + n],
                    "score": float(count),
                })
    out.sort(key=lambda r: (-r["score"], r["triplet"], r["duration"]))
    return out[:max_per_video]


# split, export and slots

def clipset_members(split, clipset):
    """The clips of one clip set of `CLIPSETS`, from the `read_split` dict:
    the test clips, then the validation clips, as the set names them."""
    return [c for name in CLIP_SPLITS[clipset] for c in split[name]]


VAL_SKIPPED = "no val clip holds a true instance"


def active_clipsets(split, has_truth=None):
    """The clip sets of `CLIPSETS` that a split can score. A split with no
    validation clip has no val set. With `has_truth`, a function from a clip
    to True when the clip holds a true instance, val also drops when no val
    clip holds one. test and testval stay as they were."""
    def scorable(clipset):
        if clipset != "val":
            return True
        return bool(split["val"]) and (
            has_truth is None or any(has_truth(c) for c in split["val"]))
    return [c for c in CLIPSETS if scorable(c)]


def read_split(path):
    """`{"train", "val", "test"}` clip lists of one training run. The train
    clips are the clips that are not test or validation clips."""
    with open(path) as f:
        doc = json.load(f)
    info = doc["split_info"]
    test = sorted(info["test_clips"])
    val = sorted(info["val_clips"])
    held = set(test) | set(val)
    train = sorted(c for c in doc["video_ids"] if c not in held)
    if len(train) != info["clips"]["train"]:
        raise SystemExit("%s: %d train clips, split_info says %d"
                         % (path, len(train), info["clips"]["train"]))
    return {"train": train, "val": val, "test": test}


def cut_by_frame(frame_ids, arrays):
    """`{clip: {"frames": ..., name: array[index], ...}}`: every array of
    `arrays` (a dict of name to a row-aligned array) cut into clips by
    `frame_ids` ("clip/frame"), each clip in frame order."""
    rows = defaultdict(list)
    for row, fid in enumerate(frame_ids):
        clip, frame = str(fid).rsplit("/", 1)
        rows[clip].append((int(frame), row))
    clips = {}
    for clip, pairs in rows.items():
        pairs.sort()
        index = np.array([r for _, r in pairs], dtype=int)
        clip_out = {"frames": np.array([t for t, _ in pairs], dtype=int)}
        for name, array in arrays.items():
            clip_out[name] = array[index]
        clips[clip] = clip_out
    return clips


def read_export(path):
    """`{"model_name", "P", "N", "clips"}` of one export. `clips[c]` holds
    `frames` and the rows of `latents`, `bindings` and `gt_boxes`, in frame
    order. `N` is the slot count, read from `gt_boxes`."""
    z = np.load(path)
    clips = cut_by_frame(z["frame_ids"], {"latents": z["latents"],
                                          "bindings": z["bindings"],
                                          "gt_boxes": z["gt_boxes"]})
    return {"model_name": str(z["model_name"]), "P": int(z["P"]),
            "N": int(np.asarray(z["gt_boxes"]).shape[1]), "clips": clips}


def dataset_spec(name, root=ROOT, export=None, run=None, truth=None):
    """The export, truth directory and split file of one dataset.

    `export` and `run` name a learned export and its training run folder.
    Without them the spec uses `EXPORTS` and `RUNS`. `truth` replaces the
    truth directory.
    """
    default, truth_dir = DATASETS[name]
    if export is None and run is not None:
        raise SystemExit("a run folder needs its export, for the latents")
    if export is not None and truth is None:
        truth_dir = OFFICIAL_TRUTH.get(name, truth_dir)
    if truth is not None:
        truth_dir = truth
    if export is None:
        export = os.path.join(root, EXPORTS, default)
        model_name = str(np.load(export)["model_name"])
        split = os.path.join(root, RUNS, model_name, "loaded_videos.json")
    elif run is None:
        raise SystemExit("an export needs its run folder, for the split")
    else:
        split = os.path.join(run, "loaded_videos.json")
    return {"name": name, "export": export,
            "truth": os.path.join(root, truth_dir), "split": split}


def track_of_slot(doc, num_slots):
    """`{slot: tid}`: the inverse of the slot map of the bake."""
    return dict((slot, tid)
                for tid, slot in slot_of_tid(doc, num_slots).items())


def letterbox(box, width, height):
    """A source box on the canvas, as the bake places it: a copy of
    `_scale_bbox_to_canvas` in `model/loaders/labeled_objects.py`."""
    s = min(CANVAS_W / float(width), CANVAS_H / float(height))
    off_x = (CANVAS_W - width * s) / 2.0
    off_y = (CANVAS_H - height * s) / 2.0

    def px(value, limit):
        return int(np.clip(np.floor(value + 0.5), 0, limit - 1))

    return (px(box[0] * s + off_x, CANVAS_W), px(box[1] * s + off_y, CANVAS_H),
            px(box[2] * s + off_x, CANVAS_W), px(box[3] * s + off_y, CANVAS_H))


def slot_box_mismatches(doc, clip, num_slots):
    """`(checked, off)`: the filled slot boxes of one clip, and those more
    than 1 pixel from the true box of their track. `off` is 0 when the slot
    map here is the slot map of the bake."""
    slots = slot_of_tid(doc, num_slots)
    frames = _boxes_per_frame(doc)
    checked = off = 0
    for i, t in enumerate(clip["frames"]):
        if t >= len(frames):
            continue
        for tid, box in frames[t].items():
            if tid not in slots:
                continue
            want = np.array(letterbox(box, doc["width"], doc["height"]))
            got = np.asarray(clip["gt_boxes"][i, slots[tid]])
            checked += 1
            off += int(np.abs(want - got).max() > 1)
    return checked, off


# the probe

def relation_counts(latents, bindings, num_preds, num_slots):
    """`counts[r, a, b, p]`: the units of row r that bind slots (a, b) with
    bit (u, p) on. A bit is on when it rounds to 1."""
    bits = np.round(np.asarray(latents, dtype=np.float64))
    bits = bits.reshape(len(bits), -1, num_preds) > 0
    bindings = np.asarray(bindings)
    out = np.zeros((len(bits), num_slots, num_slots, num_preds))
    for sa in range(num_slots):
        for sb in range(num_slots):
            unit = (bindings[:, :, 0] == sa) & (bindings[:, :, 1] == sb)
            out[:, sa, sb, :] = (bits & unit[:, :, None]).sum(axis=1)
    return out


def slot_pair_rows(doc, clip, num_slots):
    """Yield `(i, t, sa, sb, subject tid, object tid)` for each frame row
    `i` (absolute frame `t`) and each ordered pair of distinct slots whose
    tracks both have a box at `t`. The shared rule of `probe_rows` and
    `fact_rows`."""
    track = track_of_slot(doc, num_slots)
    frames = _boxes_per_frame(doc)
    for i, t in enumerate(clip["frames"]):
        t = int(t)
        if t >= len(frames):
            continue
        for sa in sorted(track):
            for sb in sorted(track):
                if sa == sb:
                    continue
                if track[sa] not in frames[t] or track[sb] not in frames[t]:
                    continue
                yield i, t, sa, sb, track[sa], track[sb]


def probe_rows(doc, clip, num_preds, vocabulary, num_slots):
    """`(keys, X, Y)`: one row for each frame t and each ordered pair of
    slots whose tracks have a box at t. `keys[i]` is `(t, subject tid, object
    tid)`, `X` holds the relation counts and `Y` the true names (None when
    `vocabulary` is None)."""
    counts = relation_counts(clip["latents"], clip["bindings"], num_preds,
                             num_slots)
    keys, rows = [], []
    for i, t, sa, sb, s_tid, o_tid in slot_pair_rows(doc, clip, num_slots):
        keys.append((t, s_tid, o_tid))
        rows.append(counts[i, sa, sb])
    X = np.array(rows, dtype=np.float64).reshape(len(keys), num_preds)
    if vocabulary is None:
        return keys, X, None
    column = dict((name, v) for v, name in enumerate(vocabulary))
    where = dict((key, i) for i, key in enumerate(keys))
    Y = np.zeros((len(keys), len(vocabulary)))
    for rel in doc.get("relation_instances", []):
        v = column.get(rel["predicate"])
        if v is None:
            continue
        for t in range(int(rel["begin_fid"]), int(rel["end_fid"])):
            i = where.get((t, rel["subject_tid"], rel["object_tid"]))
            if i is not None:
                Y[i, v] = 1.0
    return keys, X, Y


def ridge_readout(train_counts, train_labels, eval_counts, alpha=RIDGE_ALPHA):
    """`(scores, thresholds)` of the ridge readout on the eval rows.

    The threshold of name v is the k-th largest train score of v, with k the
    train rows of v. Rounding to 9 decimals keeps the BLAS thread count out.
    """
    train_counts = np.asarray(train_counts, dtype=np.float64)
    eval_counts = np.asarray(eval_counts, dtype=np.float64).reshape(
        -1, train_counts.shape[1])
    both = np.round(ridge_probe_multi(
        train_counts, train_labels, np.vstack([train_counts, eval_counts]),
        alpha=alpha), 9)
    train, scores = both[:len(train_counts)], both[len(train_counts):]
    thresholds = np.full(train_labels.shape[1], np.inf)
    for v in range(train_labels.shape[1]):
        k = int(np.asarray(train_labels)[:, v].sum())
        if k > 0:
            thresholds[v] = np.sort(train[:, v])[::-1][k - 1]
    return scores, thresholds


def one_to_one(counts, labels):
    """`(names, agreement)`: the many-to-one map. Each predicate takes the
    name that holds most often on its rows, or -1. `agreement` is the share
    of its rows with that name."""
    on = (np.asarray(counts) > 0).astype(np.float64)
    together = on.T.dot(np.asarray(labels, dtype=np.float64))
    names = np.full(on.shape[1], -1, dtype=int)
    agreement = np.zeros(on.shape[1])
    for p in range(on.shape[1]):
        if together[p].max() > 0:
            names[p] = int(np.argmax(together[p]))
            agreement[p] = together[p, names[p]] / on[:, p].sum()
    return names, agreement


# `one_to_one` is the map of the routes m1_cv and m1_fit. The route
# one_to_one uses `one_to_one_assignment`.


def one_to_one_scores(counts, names, agreement, n_names):
    """`(scores, thresholds)` of a name map: the score of name v on a row is
    the largest agreement of an on predicate with name v, else 0."""
    counts = np.asarray(counts)
    scores = np.zeros((len(counts), n_names))
    for p, v in enumerate(names):
        if v < 0:
            continue
        hold = counts[:, p] > 0
        scores[hold, v] = np.maximum(scores[hold, v], agreement[p])
    return scores, np.full(n_names, 1e-12)


def one_to_one_assignment(counts, labels):
    """`(names, agreement)` with each name on one predicate at most, by the
    Hungarian method (Xie et al. 2016). Other predicates get -1."""
    from scipy.optimize import linear_sum_assignment
    on = (np.asarray(counts) > 0).astype(np.float64)
    together = on.T.dot(np.asarray(labels, dtype=np.float64))
    names = np.full(on.shape[1], -1, dtype=int)
    agreement = np.zeros(on.shape[1])
    rows, cols = linear_sum_assignment(-together)
    for p, v in zip(rows, cols):
        if together[p, v] > 0:
            names[p] = int(v)
            agreement[p] = together[p, v] / on[:, p].sum()
    return names, agreement


def jaccard_assignment(counts, labels):
    """`(names, agreement)`: the one-to-one map of the largest total Jaccard
    index (the report of 15/09, Hungarian method). `agreement` holds the
    Jaccard index of each match. A predicate with no partner, or with
    Jaccard 0 to its partner, gets -1."""
    from scipy.optimize import linear_sum_assignment
    on = (np.asarray(counts) > 0).astype(np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    together = on.T.dot(labels)
    on_count = on.sum(axis=0)
    label_count = labels.sum(axis=0)
    union = on_count[:, None] + label_count[None, :] - together
    jaccard = np.divide(together, union, out=np.zeros_like(together),
                        where=union > 0)
    names = np.full(on.shape[1], -1, dtype=int)
    agreement = np.zeros(on.shape[1])
    rows, cols = linear_sum_assignment(-jaccard)
    for p, v in zip(rows, cols):
        if jaccard[p, v] > 0:
            names[p] = int(v)
            agreement[p] = jaccard[p, v]
    return names, agreement


def probe_matrices(docs, export, clips, vocabulary):
    """`(X, Y, clip_of_row)` of the probe rows of `clips`, in clip order."""
    P, N = export["P"], export["N"]
    X_parts, Y_parts, owner = [], [], []
    for clip in clips:
        _, X, Y = probe_rows(docs[clip], export["clips"][clip], P,
                             vocabulary, N)
        X_parts.append(X)
        Y_parts.append(Y)
        owner += [clip] * len(X)
    X = np.vstack(X_parts + [np.zeros((0, P))])
    Y = np.vstack(Y_parts + [np.zeros((0, len(vocabulary)))])
    return X, Y, np.array(owner)


def held_rows(docs, export, clips, vocabulary):
    """`{clip: (keys, X, Y)}`: the probe rows of each clip."""
    return dict((clip, probe_rows(docs[clip], export["clips"][clip],
                                  export["P"], vocabulary, export["N"]))
                for clip in clips)


def readout_scores(route, train, held, n_test, alpha=RIDGE_ALPHA,
                   fit="test"):
    """`(scores, thresholds, names, agreement)` of one readout on the held
    rows.

    `train` and `held` are `(counts, labels)`. `m1_fit` fits on the first
    `n_test` held rows, the test clips. With `fit` "val" it fits on the held
    rows after them, the validation clips, for the clip set val. The other
    routes fit on the train rows only. `names` is None for `ridge`.
    """
    n_names = train[1].shape[1]
    if route == "ridge":
        scores, thresholds = ridge_readout(train[0], train[1], held[0], alpha)
        return scores, thresholds, None, None
    if route == "m1_cv":
        names, agreement = one_to_one(train[0], train[1])
    elif route == "m1_fit":
        if fit == "val":
            names, agreement = one_to_one(held[0][n_test:], held[1][n_test:])
        else:
            names, agreement = one_to_one(held[0][:n_test], held[1][:n_test])
    elif route == "one_to_one":
        names, agreement = one_to_one_assignment(train[0], train[1])
    elif route == "jaccard_1to1":
        names, agreement = jaccard_assignment(train[0], train[1])
    else:
        raise ValueError("unknown route %r" % (route,))
    scores, thresholds = one_to_one_scores(held[0], names, agreement, n_names)
    return scores, thresholds, names, agreement


def frames_to_instances(doc, keys, scores, thresholds, vocabulary,
                        max_per_video=TOP_RETURNS):
    """The relation instances of a clip: each run of consecutive frames on
    which one name is on (score at or above its threshold) for one track
    pair. The score of an instance is the mean of its frame scores."""
    category = dict((so["tid"], so["category"])
                    for so in doc.get("subject/objects", []))
    frames = _boxes_per_frame(doc)
    scores = np.asarray(scores)
    on = scores >= np.asarray(thresholds)[None, :]
    cells = defaultdict(list)
    for i, v in zip(*np.nonzero(on)):
        t, s_tid, o_tid = keys[i]
        cells[(s_tid, o_tid, int(v))].append((t, float(scores[i, v])))
    out = []
    for key in sorted(cells, key=lambda k: (str(k[0]), str(k[1]), k[2])):
        s_tid, o_tid, v = key
        points = sorted(cells[key])
        start = 0
        for j in range(1, len(points) + 1):
            if j < len(points) and points[j][0] == points[j - 1][0] + 1:
                continue
            run = points[start:j]
            begin, end = run[0][0], run[-1][0] + 1
            out.append({
                "triplet": (category[s_tid], vocabulary[v], category[o_tid]),
                "duration": (begin, end),
                "sub_traj": [frames[t][s_tid] for t in range(begin, end)],
                "obj_traj": [frames[t][o_tid] for t in range(begin, end)],
                "score": float(np.mean([p[1] for p in run])),
            })
            start = j
    out.sort(key=lambda r: (-r["score"], r["triplet"], r["duration"]))
    return out[:max_per_video]


def probe_predictions(docs, export, split, vocabulary, route,
                      alpha=RIDGE_ALPHA, train=None, rows=None, fit="test"):
    """`(predictions by clip, diagnostics)` of one route on the test and
    validation clips. `train` is `probe_matrices` of the train clips and
    `rows` is `held_rows` of the held clips. Both are built when absent.
    `fit` "val" is for `m1_fit` only (see `readout_scores`)."""
    P = export["P"]
    held = split["test"] + split["val"]
    if train is None:
        train = probe_matrices(docs, export, split["train"], vocabulary)
    if rows is None:
        rows = held_rows(docs, export, held, vocabulary)
    X_train, Y_train = train[0], train[1]
    X_eval = np.vstack([rows[c][1] for c in held] + [np.zeros((0, P))])
    Y_eval = np.vstack([rows[c][2] for c in held]
                       + [np.zeros((0, len(vocabulary)))])
    names_out = vocabulary
    diagnostics = {
        "route": route,
        "train_rows": int(len(X_train)),
        "train_positives": dict((name, int(Y_train[:, v].sum()))
                                for v, name in enumerate(vocabulary)),
    }
    if route == "fosae_names":
        names_out = ["pred_%d" % p for p in range(P)]
        scores = X_eval
        thresholds = np.full(P, 0.5)
    else:
        n_test = sum(len(rows[c][0]) for c in split["test"])
        scores, thresholds, names, agreement = readout_scores(
            route, (X_train, Y_train), (X_eval, Y_eval), n_test, alpha, fit)
        if names is None:
            diagnostics["alpha"] = alpha
            diagnostics["thresholds"] = dict(
                (name, float(thresholds[v]) if np.isfinite(thresholds[v])
                 else None)
                for v, name in enumerate(vocabulary))
        else:
            diagnostics["map"] = dict(
                (str(p), vocabulary[v] if v >= 0 else None)
                for p, v in enumerate(names))
            diagnostics["agreement"] = dict(
                (str(p), float(a)) for p, a in enumerate(agreement))
    predictions = {}
    lo = 0
    for clip in held:
        keys = rows[clip][0]
        hi = lo + len(keys)
        predictions[clip] = frames_to_instances(
            docs[clip], keys, scores[lo:hi], thresholds, names_out)
        lo = hi
    return predictions, diagnostics


# the fact predictor (interface C2)

def read_fact_export(path):
    """`{"vocabulary", "num_objs", "clips"}` of one fact-space export: the
    layout of `planner/oracle_source.py` (`oracle_rows`), one bit for each
    frame, ordered slot pair and predicate. `clips[c]` holds `frames` and
    the rows of `latents`, in frame order. A `latents` width that does not
    match `num_objs` and the predicate count stops the run."""
    z = np.load(path)
    num_objs = int(z["num_objs"])
    vocab = [str(p) for p in z["predicates"]]
    width = num_objs * (num_objs - 1) * len(vocab)
    got = int(np.asarray(z["latents"]).shape[1])
    if got != width:
        raise SystemExit(
            "%s: latents has %d columns, expected %d objects, %d - 1 "
            "objects and %d predicates to give %d"
            % (path, got, num_objs, num_objs, len(vocab), width))
    clips = cut_by_frame(z["frame_ids"], {"latents": z["latents"]})
    return {"vocabulary": vocab, "num_objs": num_objs, "clips": clips}


def require_clips(export, clips):
    """Stop with `SystemExit` when a clip of `clips` is absent from
    `export["clips"]`, the method of `fe.load_rung` for a learned export."""
    missing = sorted(c for c in clips if c not in export["clips"])
    if missing:
        raise SystemExit("the export holds no clip %r" % missing[0])


def fact_rows(doc, clip, vocab, num_objs):
    """`(keys, scores)`: the fact rows of one clip, the rule of
    `probe_rows`. `scores[i, v]` is 1.0 when predicate `v` holds on the
    ordered slot pair of row `i`, else 0.0."""
    from planner.relation_oracle import _pair_index
    pairs = _pair_index(num_objs)
    keys, bits = [], []
    for i, t, sa, sb, s_tid, o_tid in slot_pair_rows(doc, clip, num_objs):
        keys.append((t, s_tid, o_tid))
        lo = pairs[(sa, sb)] * len(vocab)
        bits.append(clip["latents"][i][lo:lo + len(vocab)])
    scores = np.array(bits, dtype=np.float64).reshape(len(keys), len(vocab))
    return keys, scores


def fact_predictions(docs, export, clips, max_per_video=TOP_RETURNS):
    """`{clip: predictions}` of the fact predictor (random-baselines design
    section 4): predicate v is on at a row when its bit is 1, score 1.0,
    threshold 0.5."""
    require_clips(export, clips)
    vocab, num_objs = export["vocabulary"], export["num_objs"]
    thresholds = np.full(len(vocab), 0.5)
    out = {}
    for clip in clips:
        keys, scores = fact_rows(docs[clip], export["clips"][clip], vocab,
                                 num_objs)
        out[clip] = frames_to_instances(docs[clip], keys, scores,
                                        thresholds, vocab, max_per_video)
    return out


def fact_block(docs, truth, split, evaluate, export):
    """`{"test", "testval", "val"}` official score of the fact predictor on
    `export`, the layout of `read_fact_export`. `n_clips` counts only the
    clips with a true instance, the convention of `run_dataset`'s rows. A
    split with no validation clip has no `val` key."""
    held = split["test"] + split["val"]
    predictions = fact_predictions(docs, export, held)
    out = {}
    for clipset in active_clipsets(split, lambda c: bool(truth[c])):
        members = clipset_members(split, clipset)
        gt = dict((c, truth[c]) for c in members)
        scored = [c for c in members if gt[c]]
        pred = dict((c, predictions.get(c, [])) for c in members)
        out[clipset] = {"official": score(evaluate, gt, pred,
                                          top_returns=TOP_RETURNS),
                        "n_clips": len(scored),
                        "n_instances": sum(len(gt[c]) for c in members)}
    return out


# files and the run

OFFICIAL_KEYS = ("mAP", "R@50", "R@100", "P@1", "P@5", "P@10")


def choice_b(name, rows, date=None):
    """`{"all_zero": True, "date"}` when the six official numbers of
    `fosae_names` are 0 on each clip set. A number above 0 stops the run."""
    for row in rows:
        if row["predictor"] != "fosae_names":
            continue
        for key in OFFICIAL_KEYS:
            value = row["official"][key]
            if value > 0:
                raise SystemExit("%s %s fosae_names %s = %.4f: choice b "
                                 "expects 0, so the work stops until the "
                                 "cause is known" % (name, row["clips"], key,
                                                      value))
    if date is None:
        date = datetime.date.today().isoformat()
    return {"all_zero": True, "date": date}


def _jsonable(pred):
    """One prediction in the official form, with plain JSON types."""
    return {"triplet": [str(x) for x in pred["triplet"]],
            "score": float(pred["score"]),
            "duration": [int(pred["duration"][0]), int(pred["duration"][1])],
            "sub_traj": [list(box) for box in pred["sub_traj"]],
            "obj_traj": [list(box) for box in pred["obj_traj"]]}


def write_predictions(path, predictions, details):
    """Write one prediction file in the official JSON form and return its
    `results` as read back, so that the evaluator scores the file."""
    payload = {"version": "VERSION 1.0",
               "results": dict((vid, [_jsonable(p) for p in preds])
                               for vid, preds in sorted(predictions.items())),
               "external_data": {"used": False, "details": details}}
    with open(path, "w") as f:
        json.dump(payload, f)
    with open(path) as f:
        return json.load(f)["results"]


def _rel(path):
    """A path relative to the repository root, for the metrics file."""
    return os.path.relpath(os.path.abspath(path), ROOT)


def run_dataset(spec, out_dir, official, crosscheck=None,
                fact_export_path=None):
    """Score every predictor on one dataset, write the prediction files and
    `metrics_<name>.json` into `out_dir`, and return the metrics. `official`
    and `crosscheck` come from `pinned_evaluator`. `fact_export_path`, the
    layout of `read_fact_export`, adds the `fact` key, and `fact_check`
    scores the unchanged oracle of `spec["truth"]` by the same predictor."""
    name = spec["name"]
    split = read_split(spec["split"])
    export = read_export(spec["export"])
    clips = split["train"] + split["val"] + split["test"]
    if set(export["clips"]) != set(clips):
        raise SystemExit("%s: the export clips and the split clips differ"
                         % name)
    docs = {}
    for clip in clips:
        with open(os.path.join(spec["truth"], clip + ".json")) as f:
            docs[clip] = json.load(f)
    held = split["test"] + split["val"]
    truth = dict((clip, relation_instances(docs[clip])) for clip in held)
    dropped = sum(len(docs[c].get("relation_instances", [])) - len(truth[c])
                  for c in held)
    # A new clip set must not stop a run that worked before: a val set with
    # no true instance is left out, and the metrics file says so.
    clipsets = active_clipsets(split, lambda c: bool(truth[c]))
    val_skipped = (VAL_SKIPPED if split["val"] and "val" not in clipsets
                   else None)

    prior = TripletPrior()
    for clip in split["train"]:
        prior.count(docs[clip])
    vocabulary = sorted(prior.overall)
    if not vocabulary:
        raise SystemExit("%s: the train clips hold no relation" % name)

    predictions = {
        "perfect": dict((c, perfect_predictions(truth[c])) for c in held),
        "frequency": dict(
            (c, frequency_predictions(docs[c], prior, TOP_K, TOP_RETURNS))
            for c in held),
    }
    train = probe_matrices(docs, export, split["train"], vocabulary)
    rows_held = held_rows(docs, export, held, vocabulary)
    probe = {}
    for route in ROUTES:
        predictions[route], probe[route] = probe_predictions(
            docs, export, split, vocabulary, route, train=train,
            rows=rows_held)
    # The clip set val has its own m1_fit: its map is fitted on the val
    # clips, so that no test clip enters a score of val.
    val_fit = probe_val = None
    if "val" in clipsets:
        val_fit, diag = probe_predictions(
            docs, export, split, vocabulary, "m1_fit", train=train,
            rows=rows_held, fit="val")
        probe_val = {"m1_fit": diag}

    from metrics import naming
    X_tr, Y_tr, c_tr = train
    X_te, Y_te, _ = probe_matrices(docs, export, split["test"], vocabulary)
    m1, _ = one_to_one(X_tr, Y_tr)
    pred_of_name, coverage = naming.true_name_direction(X_tr, Y_tr)
    naming_block = {
        "m1_cv_map": dict((str(p), vocabulary[v] if v >= 0 else None)
                          for p, v in enumerate(m1)),
        "lift_test": dict((str(p), None if np.isnan(x) else float(x))
                          for p, x in enumerate(naming.lift(X_te, Y_te, m1))),
        "shuffle_train": dict((str(p), r) for p, r in
                              naming.shuffle_test(X_tr, Y_tr, c_tr, m1).items()),
        "stability_train": naming.stability(X_tr, Y_tr, c_tr, one_to_one),
        "true_name_map": dict((vocabulary[v], int(p))
                              for v, p in enumerate(pred_of_name)),
        "true_name_coverage_train": dict((vocabulary[v], float(x))
                                         for v, x in enumerate(coverage)),
        "true_name_test": naming.name_scores(X_te, Y_te, pred_of_name),
    }
    naming_block["true_name_test"]["per_name"] = dict(
        (vocabulary[v], s)
        for v, s in naming_block["true_name_test"]["per_name"].items())

    from metrics import namefree
    C_te, L_te = X_te > 0, Y_te > 0
    name_free = {
        "bcubed": namefree.bcubed_extended(C_te, L_te),
        "v_measure_ari": namefree.vmeasure_ari(X_te, L_te),
        "cpr_pcpr": namefree.cpr_pcpr(C_te, L_te),
        "matching_15_09": namefree.frame_matching(docs, export, split["test"]),
    }

    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    files = {}
    for predictor in PREDICTORS:
        path = os.path.join(out_dir,
                            "predictions_%s_%s.json" % (name, predictor))
        files[predictor] = write_predictions(
            path, predictions[predictor],
            "%s predictor on true box tracks, export %s"
            % (predictor, _rel(spec["export"])))

    val_fit_files = None
    if val_fit is not None:
        val_fit_files = write_predictions(
            os.path.join(out_dir, "predictions_%s_m1_fit_val.json" % name),
            val_fit, "m1_fit fitted on the val clips, export %s"
            % _rel(spec["export"]))

    evaluate = official[0]
    rows = []
    self_check = {}
    for clipset in clipsets:
        members = clipset_members(split, clipset)
        gt = dict((c, truth[c]) for c in members)
        scored = [c for c in members if gt[c]]
        if not scored:
            raise SystemExit("%s %s: no clip holds a true instance"
                             % (name, clipset))
        uncut = score(evaluate, gt, files["perfect"], top_returns=None)
        expected = float(np.mean([min(1.0, float(TOP_RETURNS) / len(gt[c]))
                                  for c in scored]))
        self_check[clipset] = {
            "perfect_uncut_mAP": uncut["mAP"],
            "perfect_cut_expected": round(expected, 4),
            "clips_over_200": sum(1 for c in scored
                                  if len(gt[c]) > TOP_RETURNS),
            "pass": uncut["mAP"] == 1.0,
        }
        for predictor in PREDICTORS:
            made = files[predictor]
            if clipset == "val" and predictor == "m1_fit":
                made = val_fit_files
            pred = dict((c, made.get(c, [])) for c in members)
            row = {"clips": clipset, "predictor": predictor,
                   "n_clips": len(scored),
                   "n_instances": sum(len(gt[c]) for c in members),
                   "official": score(evaluate, gt, pred,
                                     top_returns=TOP_RETURNS),
                   "clip_ap": clip_aps(evaluate, gt, pred,
                                       top_returns=TOP_RETURNS)}
            if crosscheck is not None:
                try:
                    row["crosscheck"] = score(crosscheck[0], gt, pred)
                except (IndexError, ValueError) as exc:
                    row["crosscheck"] = {"error": "%s: %s"
                                         % (type(exc).__name__, exc)}
            rows.append(row)

    choice = choice_b(name, rows)

    checked = off = 0
    for clip in clips:
        n_checked, n_off = slot_box_mismatches(docs[clip],
                                               export["clips"][clip],
                                               export["N"])
        checked += n_checked
        off += n_off
    stub = getattr(sys.modules.get("tqdm"), "__file__", None) is None
    metrics = {
        "dataset": name,
        "export": _rel(spec["export"]),
        "model_name": export["model_name"],
        "truth": _rel(spec["truth"]),
        "split": _rel(spec["split"]),
        "evaluator": official[1],
        "crosscheck": crosscheck[1] if crosscheck is not None else None,
        "tqdm": "stub" if stub else "package",
        "parameters": {"top_returns": TOP_RETURNS, "viou_threshold": 0.5,
                       "top_k": TOP_K, "num_slots": export["N"],
                       "ridge_alpha": RIDGE_ALPHA},
        "clips": dict((k, len(v)) for k, v in split.items()),
        "test_clips": split["test"],
        "val_clips": split["val"],
        "vocabulary": vocabulary,
        "truth_dropped": dropped,
        "slot_boxes": {"checked": checked, "off_by_more_than_1px": off},
        "self_check": self_check,
        "probe": probe,
        "naming": naming_block,
        "name_free": name_free,
        "choice_b": choice,
        "rows": rows,
    }
    if probe_val is not None:
        metrics["probe_val"] = probe_val
    if val_skipped:
        metrics["val_skipped"] = val_skipped
    if fact_export_path:
        from planner import oracle_source
        metrics["fact"] = fact_block(docs, truth, split, evaluate,
                                     read_fact_export(fact_export_path))
        check_path = os.path.join(out_dir, "oracle_check_%s.npz" % name)
        oracle_source.build(spec["truth"], spec["export"], check_path,
                            num_objs=export["N"])
        metrics["fact_check"] = fact_block(docs, truth, split, evaluate,
                                           read_fact_export(check_path))
    with open(os.path.join(out_dir, "metrics_%s.json" % name), "w") as f:
        json.dump(metrics, f, indent=1, sort_keys=True)
    return metrics


# report tables

def load_metrics(out_dir):
    """`{dataset: metrics}` of every metrics file in `out_dir`, ladder order."""
    found = {}
    for name in LADDER:
        path = os.path.join(out_dir, "metrics_%s.json" % name)
        if os.path.exists(path):
            with open(path) as f:
                found[name] = json.load(f)
    if not found:
        raise SystemExit("no metrics_<dataset>.json in %s" % out_dir)
    return found


def _row(metrics, clipset, predictor):
    """The row of one clip set and one predictor, or None when it is absent."""
    for r in metrics["rows"]:
        if r["clips"] == clipset and r["predictor"] == predictor:
            return r
    return None


def _shown(metrics, clipset):
    """The rows of the report tables, in `PREDICTORS` order. `fosae_names`
    drops when choice b found six zeros."""
    zero = (metrics.get("choice_b") or {}).get("all_zero") is True
    out = []
    for predictor in PREDICTORS:
        r = _row(metrics, clipset, predictor)
        if r is None or (zero and predictor == "fosae_names"):
            continue
        out.append(r)
    return out


def markdown_tables(out_dir):
    """Tables C.1 to C.3 of the report and the reading rules, applied."""
    metrics = load_metrics(out_dir)
    keys = OFFICIAL_KEYS
    out = ["**C.1 Self-check.**", "",
           "| dataset | clips | perfect, no cut | perfect, cut 200 "
           "| expected with cut | clips over 200 |",
           "|---|---|---|---|---|---|"]
    for name, m in metrics.items():
        for clipset in CLIPSETS:
            if clipset not in m["self_check"]:
                continue    # an older metrics file has no val
            check = m["self_check"][clipset]
            out.append("| %s | %s | %.4f | %.4f | %.4f | %d |" % (
                LABELS[name], clipset, check["perfect_uncut_mAP"],
                _row(m, clipset, "perfect")["official"]["mAP"],
                check["perfect_cut_expected"], check["clips_over_200"]))
    out += ["", "**C.2 Triplet mAP, official.**", "",
            "| dataset | clips | predictor | " + " | ".join(keys)
            + " | scored clips | instances |",
            "|---|---|---|" + "---|" * len(keys) + "---|---|"]
    for clipset in CLIPSETS:
        for name, m in metrics.items():
            for r in _shown(m, clipset):
                predictor = r["predictor"]
                out.append("| %s | %s | %s | %s | %d | %d |" % (
                    LABELS[name], clipset, predictor,
                    " | ".join("%.4f" % r["official"][k] for k in keys),
                    r["n_clips"], r["n_instances"]))
    out += ["", "**C.3 Cross-check.** xdshang 1b4de17 minus NExTplusplus "
            "b556513, on the same files. The code of the two differs in two "
            "points only: xdshang has no cut at 200, and it does not round "
            "to 4 decimals (A1:26-36). A row with more than 200 predictions "
            "in a clip can differ for the first reason.", "",
            "| dataset | clips | predictor | " + " | ".join(keys) + " |",
            "|---|---|---|" + "---|" * len(keys)]
    for clipset in CLIPSETS:
        for name, m in metrics.items():
            for r in _shown(m, clipset):
                predictor = r["predictor"]
                cross = r.get("crosscheck") or {"error": "not run"}
                if "error" in cross:
                    cells = " | ".join([cross["error"]] + [""] * 5)
                else:
                    cells = " | ".join(
                        "%+.4f" % (cross[k] - r["official"][k]) for k in keys)
                out.append("| %s | %s | %s | %s |" % (
                    LABELS[name], clipset, predictor, cells))
    out += ["", "**Reading, by the rules fixed before the run.** Test "
            "clips, official numbers.", ""]
    for name, m in metrics.items():
        label = LABELS[name]
        check = m["self_check"]["test"]
        if not check["pass"]:
            out.append("- %s: perfect with no cut gives %.4f. The harness is "
                       "broken, and no other %s number counts."
                       % (label, check["perfect_uncut_mAP"], label))
            continue
        floor = _row(m, "test", "frequency")["official"]["mAP"]
        for route in ("ridge", "m1_cv", "m1_fit", "one_to_one"):
            if _row(m, "test", route) is None:
                continue
            got = _row(m, "test", route)["official"]["mAP"]
            if got <= floor:
                out.append("- %s, %s: mAP %.4f, at or below frequency %.4f. "
                           "The latent adds nothing that this metric can "
                           "see." % (label, route, got, floor))
            else:
                out.append("- %s, %s: mAP %.4f, above frequency %.4f. The "
                           "latent carries relation information that this "
                           "metric can see, with true box tracks."
                           % (label, route, got, floor))
        choice = m.get("choice_b") or {}
        if choice.get("all_zero") is True:
            out.append("- %s: Choice b: all six official numbers are 0 "
                       "(measured %s)." % (label, choice["date"]))
        elif _row(m, "test", "fosae_names") is not None:
            got = _row(m, "test", "fosae_names")["official"]["mAP"]
            out.append("- %s, fosae_names: mAP %.4f. Choice b expects 0."
                       % (label, got))
    return "\n".join(out)


# figures

COLORS = {"perfect": "#52514e", "frequency": "#2a78d6", "ridge": "#eb6834",
          "m1_cv": "#1baf7a", "m1_fit": "#eda100", "one_to_one": "#e87ba4",
          "jaccard_1to1": "#17a4b3", "fosae_names": "#4a3aa7"}
MARKERS = {"perfect": "D", "frequency": "s", "ridge": "o", "m1_cv": "^",
           "m1_fit": "v", "one_to_one": "P", "jaccard_1to1": "h",
           "fosae_names": "X"}
NAMES = {"perfect": "perfect, cut 200", "frequency": "frequency, no vision",
         "ridge": "probe, ridge readout", "m1_cv": "M-1, fit on train",
         "m1_fit": "M-1, fit on test clips",
         "one_to_one": "one-to-one, Hungarian",
         "jaccard_1to1": "one-to-one, Jaccard (15/09)",
         "fosae_names": "FOSAE names pred_p"}


def _ladder_offsets(n, half=0.4):
    """The x offsets of n markers, centred on their tick, at most `half` off."""
    if n < 2:
        return [0.0] * n
    width = 2.0 * half / (n - 1)
    return [(k - (n - 1) / 2.0) * width for k in range(n)]


def _frame(ax, ylabel):
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


def figures(out_dir, fig_dir):
    """Draw the PNG figures and return their paths: the test mAP of each
    rung, the AP of each test clip, and VRD beside the published rows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = load_metrics(out_dir)
    names = list(metrics)
    if not os.path.isdir(fig_dir):
        os.makedirs(fig_dir)
    paths = []

    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=150)
    offsets = _ladder_offsets(len(PREDICTORS))
    for k, predictor in enumerate(PREDICTORS):
        found = [(i, _row(metrics[n], "test", predictor))
                 for i, n in enumerate(names)]
        found = [(i, r) for i, r in found if r is not None]
        if not found:
            continue
        xs = [i + offsets[k] for i, _r in found]
        ys = [r["official"]["mAP"] for _i, r in found]
        ax.plot(xs, ys, linestyle="none", marker=MARKERS[predictor],
                markersize=8, color=COLORS[predictor], label=NAMES[predictor])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([LABELS[n] for n in names])
    ax.set_ylim(-0.03, 1.05)
    _frame(ax, "triplet mAP, test clips")
    ax.set_title("Official evaluator, top 200, true box tracks", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="center left",
              bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    paths.append(os.path.join(fig_dir, "triplet-map-ladder.png"))
    fig.savefig(paths[-1])
    plt.close(fig)

    shown = ("frequency", "ridge", "m1_cv")
    fig, axes = plt.subplots(1, len(names), figsize=(2.3 * len(names), 3.4),
                             dpi=150, sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        for k, predictor in enumerate(shown):
            r = _row(metrics[name], "test", predictor)
            if r is None:
                continue
            aps = sorted(r["clip_ap"].values())
            ax.plot([k] * len(aps), aps, linestyle="none",
                    marker=MARKERS[predictor], markersize=8,
                    color=COLORS[predictor], alpha=0.75)
        ax.set_xticks(range(len(shown)))
        ax.set_xticklabels(["freq", "ridge", "M-1"])
        ax.set_xlim(-0.6, len(shown) - 0.4)
        ax.set_ylim(-0.03, 1.05)
        n_clips = _row(metrics[name], "test", "perfect")["n_clips"]
        ax.set_title("%s, %d clips" % (LABELS[name], n_clips), fontsize=9)
        _frame(ax, "AP of one test clip" if ax is axes[0][0] else "")
    fig.tight_layout()
    paths.append(os.path.join(fig_dir, "triplet-clip-ap.png"))
    fig.savefig(paths[-1])
    plt.close(fig)

    if "vidvrd" in metrics:
        fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
        for label, value in PUBLISHED:
            ax.axhline(value, color="#9a9893", linewidth=1.0,
                       linestyle="--")
            ax.text(len(PREDICTORS) - 0.45, value + 1.0,
                    "%s %.2f" % (label, value), fontsize=7,
                    color="#52514e", ha="right")
        for k, predictor in enumerate(PREDICTORS):
            r = _row(metrics["vidvrd"], "test", predictor)
            if r is None:
                continue
            y = 100.0 * r["official"]["mAP"]
            ax.plot([k], [y], linestyle="none", marker=MARKERS[predictor],
                    markersize=9, color=COLORS[predictor])
            ax.text(k + 0.12, y, "%.2f" % y, fontsize=7, color="#0b0b0b",
                    va="center")
        ax.set_xticks(range(len(PREDICTORS)))
        ax.set_xticklabels(list(PREDICTORS), rotation=30, ha="right",
                           fontsize=7)
        ax.set_xlim(-0.5, len(PREDICTORS) - 0.4)
        ax.set_ylim(0, 105)
        _frame(ax, "mAP, 0 to 100")
        ax.set_title("VRD: %d test clips.\n"
                     "The published rows use the 200 official test clips."
                     % metrics["vidvrd"]["clips"]["test"],
                     fontsize=8)
        fig.tight_layout()
        paths.append(os.path.join(fig_dir, "triplet-vidvrd-ladder.png"))
        fig.savefig(paths[-1])
        plt.close(fig)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", choices=LADDER,
                    help="the rung to score")
    ap.add_argument("--out", required=True,
                    help="the directory of the prediction and metrics files")
    ap.add_argument("--tables", action="store_true",
                    help="print tables C.1 to C.3 from the metrics in --out")
    ap.add_argument("--figures", metavar="DIR",
                    help="draw the PNG figures from the metrics in --out")
    ap.add_argument("--export", help="a learned export; needs --run")
    ap.add_argument("--run", help="the training run folder of --export")
    ap.add_argument("--truth", help="a truth folder instead of the default")
    ap.add_argument("--fact-export",
                    help="a fact-space export, the layout of "
                    "read_fact_export; needs --run")
    args = ap.parse_args(argv)
    if args.figures:
        for path in figures(args.out, args.figures):
            print("wrote %s" % path)
        return 0
    if args.tables:
        print(markdown_tables(args.out))
        return 0
    if not args.dataset:
        ap.error("--dataset is necessary to score a rung")
    if args.fact_export and not args.run:
        ap.error("--fact-export needs --run")
    official = pinned_evaluator(OFFICIAL)
    crosscheck = pinned_evaluator(CROSSCHECK)
    spec = dataset_spec(args.dataset, export=args.export, run=args.run,
                        truth=args.truth)
    metrics = run_dataset(spec, args.out, official, crosscheck,
                          fact_export_path=args.fact_export)
    for row in metrics["rows"]:
        o = row["official"]
        print("%-4s %-8s %-10s mAP %.4f  R@50 %.4f  R@100 %.4f  P@1 %.4f  "
              "P@5 %.4f  P@10 %.4f  clips %d  instances %d" % (
                  LABELS[args.dataset], row["clips"], row["predictor"],
                  o["mAP"], o["R@50"], o["R@100"], o["P@1"], o["P@5"],
                  o["P@10"], row["n_clips"], row["n_instances"]))
    print("slot boxes off by more than 1 px: %d of %d"
          % (metrics["slot_boxes"]["off_by_more_than_1px"],
             metrics["slot_boxes"]["checked"]))
    if not all(c["pass"] for c in metrics["self_check"].values()):
        print("SELF-CHECK FAILED: perfect with no cut is not 1.0. The "
              "harness is broken. Report nothing else.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
