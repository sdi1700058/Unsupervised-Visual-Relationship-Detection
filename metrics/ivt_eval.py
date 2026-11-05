#!/usr/bin/env python3
"""ivtmetrics on the four rungs: the published package and an own numpy copy.

The design is `workbench/.audit-work/triplet/addendum-spec.md` section 1 and
report B.3 (`workbench/notes/reports/2026-10-25-triplet-metrics.md`).

**What it scores.** A class is one triplet (subject category, predicate,
object category). The class table holds every class of every clip of the
rung, so the columns do not change with the split. For each frame t of a
clip, the truth holds 1 in the column of each class that holds at t, and the
predictor gives one score for each column. `ivtmetrics.Recognition` 0.1.5
takes one clip as one video. It gives the AP of each column in each clip,
the NaN-mean over the clips for each column, and the NaN-mean over the
columns, for the components ivt, i, v, t, iv and it.

**Two scorers.** `package_scores` calls the package. `own_scores` computes
the same numbers in numpy, with `frame_eval.average_precision`, the rule of
scikit-learn 0.24.2. The two must agree to 1e-9. A disagreement makes the
command exit 1.

**Three faults of the package that this module guards (measured 2026-10-25).**

1. `Disentangle.decompose` finds the column of a component by position and
   checks no shape. A wrong table gives a number, not an error. So
   `recognition` and `package_scores` assert the shape (num_class, 6) and
   `table[:, 0] == range(num_class)` after `m.bank = table` and before each
   `compute_video_AP` call.
2. A component with one class makes scikit-learn return a scalar, and
   `resolve_nan` then raises TypeError. `class_table` refuses such a table.
3. `compute_video_AP("vt")` calls `sys.exit`. `COMPONENTS` does not hold
   `vt`, and `package_scores` refuses each name outside `COMPONENTS`.

`Recognition.__init__` also calls `np.seterr(divide="ignore",
invalid="ignore")` for the whole process. `recognition` puts the old state
back.

**Speed.** `Disentangle.decompose` searches the whole class table again
for each id of each frame. On VidVRD (859 classes) this took 0.28 s for
each frame, and the four VidVRD runs of job 50714216 did not end in 8 h
(measured 2026-11-04). `recognition` gives the package a copy of
`decompose` that does the search once for each component, and a frame then
takes 0.013 s. The values and the AP are those of the package: see the tests,
and the four SE files of 2026-11-01 did not change (measured 2026-11-04).

**Predictors.** All take the box tracks and the categories from the truth.

- `perfect`: the truth. Each component must give mAP 1.0.
- `frequency`: the train count of a class when a track of its subject
  category and another track of its object category have a box at t, else 0.
- `ridge`, `m1_cv` and `one_to_one`: the readouts of `triplet_eval.py`,
  fitted on the train clips. `m1_fit` fits the M-1 map on the test clips,
  the headline set, and the test and validation row uses that map.
  The score of a class at t is the largest readout score of its predicate
  name over the slot pairs at t. The tracks of such a pair have the two
  categories of the class. A class with no such pair gets a floor below
  every readout score. The predictor uses the raw score, with no
  threshold, because AP ranks.
- `fosae_any`: the number of predicates on for each pair, with no name.
- `presence`: 1 for every class of each pair of present tracks. It is the
  baseline that `fosae_any` must beat.
- The components ivt, v and iv hold the predicate. For `fosae_any` and
  `presence` they are null in the JSON file and `n/a` in the table.

    .venv-local/bin/python metrics/ivt_eval.py --dataset se \\
        --out workbench/eval/triplet/2026-10-25

numpy, scikit-learn 0.24.2 (for the package only) and the standard library,
Python 3.6.
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from metrics import frame_eval as fe            # noqa: E402
from metrics import triplet_eval as te          # noqa: E402

COMPONENTS = ("ivt", "i", "v", "t", "iv", "it")
COLUMN = {"ivt": 0, "i": 1, "v": 2, "t": 3, "iv": 4, "it": 5}
ROUTES = ("ridge", "m1_cv", "m1_fit", "one_to_one", "fosae_any",
          "presence")
PREDICTORS = ("perfect", "frequency") + ROUTES
NAMELESS = ("fosae_any", "presence")
WITH_PREDICATE = ("ivt", "v", "iv")
TOLERANCE = 1e-9


# ------------------------------------------------------------ class table

def class_list(docs):
    """The sorted triplets of every true instance of every clip."""
    found = set()
    for doc in docs.values():
        for inst in te.relation_instances(doc):
            found.add(tuple(inst["triplet"]))
    return sorted(found)


def class_table(classes):
    """The `bank` of report B.3: one row for each class, 6 integer columns.

    Columns: class, subject, predicate, object, (subject, predicate) and
    (subject, object). Each id is the rank of the value among the sorted
    values of its column. A component with fewer than 2 ids stops the run,
    because the package then raises TypeError (measured 2026-10-25).
    """
    keys = (lambda c: c[0], lambda c: c[1], lambda c: c[2],
            lambda c: (c[0], c[1]), lambda c: (c[0], c[2]))
    table = np.zeros((len(classes), 6), dtype=int)
    table[:, 0] = np.arange(len(classes))
    for j, key in enumerate(keys):
        values = sorted(set(key(c) for c in classes))
        if len(values) < 2:
            raise SystemExit("component %s has %d class; the package fails "
                             "on one" % (COMPONENTS[j + 1], len(values)))
        rank = dict((v, k) for k, v in enumerate(values))
        table[:, j + 1] = [rank[key(c)] for c in classes]
    return table


def _check_table(table, num_class):
    table = np.asarray(table)
    assert table.shape == (num_class, 6), \
        "class table %s, expected (%d, 6)" % (table.shape, num_class)
    assert np.array_equal(table[:, 0], np.arange(num_class)), \
        "column 0 of the class table is not 0 .. num_class - 1"


# --------------------------------------------------------- the own copy

def component_matrix(Y, table, component):
    """The columns of a component: the largest value of the classes of each id.

    The ids are sorted, as `Disentangle.decompose` sorts them.
    """
    if component not in COLUMN:
        raise ValueError("unknown component %r" % (component,))
    Y = np.asarray(Y)
    if component == "ivt":
        return Y
    ids = np.asarray(table)[:, COLUMN[component]]
    return np.stack([Y[:, ids == k].max(axis=1) for k in np.unique(ids)],
                    axis=1)


def own_scores(clips, table):
    """`{component: {"AP", "mAP"}}` in numpy, the rule of the package.

    `clips` is a list of `(targets, scores)`, one for each clip. The AP of a
    column in a clip is `frame_eval.average_precision`. The AP of a column
    is the NaN-mean over the clips, and the mAP is the NaN-mean over the
    columns.
    """
    _check_table(table, len(table))
    out = {}
    for component in COMPONENTS:
        per_clip = []
        for targets, scores in clips:
            T = component_matrix(targets, table, component)
            S = component_matrix(scores, table, component)
            per_clip.append([fe.average_precision(T[:, k], S[:, k])
                             for k in range(T.shape[1])])
        per_clip = np.array(per_clip, dtype=np.float64)
        ap = np.array([fe.mean_skip_nan(per_clip[:, k])
                       for k in range(per_clip.shape[1])])
        out[component] = {"AP": ap, "mAP": fe.mean_skip_nan(ap)}
    return out


# ------------------------------------------------------------ the package

def recognition(table):
    """`ivtmetrics.Recognition` with the class table as its `bank`.

    The constructor changes the numpy error state of the process, so the
    old state goes back. The shape assertion follows the assignment.
    `decompose` is the copy of `_decompose_once`, for speed.
    """
    from ivtmetrics.recognition import Recognition
    old = np.geterr()
    m = Recognition(num_class=len(table))
    np.seterr(**old)
    m.bank = np.array(table)
    m.bank.flags.writeable = False
    _check_table(m.bank, m.num_class)
    m.decompose = _decompose_once(m)
    return m


def _decompose_once(m):
    """`Disentangle.decompose` of the package, with one search of the table.

    The package searches the class table again for each id of each frame.
    This copy does the same search, with the same code, once for each
    component, and keeps the classes of each id for the next frames. The
    largest value of the classes of an id is the `np.max` of the package.
    A new `m.bank` after the first search stops the run. `recognition`
    gives a read-only copy of the table, so a change in place stops it too.
    """
    bank, groups = m.bank, {}

    def decompose(inputs, component):
        assert m.bank is bank, "the class table changed after the search"
        if component not in groups:
            column = bank[:, COLUMN[component]]
            groups[component] = [
                np.array([i for i, x in enumerate(column) if x == idx],
                         dtype=np.intp)
                for idx in sorted(np.unique(column))]
        return [np.max(np.array(inputs[same_class]))
                for same_class in groups[component]]
    return decompose


def package_scores(clips, table, components=COMPONENTS):
    """`{component: {"AP", "mAP"}}` from `Recognition.compute_video_AP`."""
    for component in components:
        if component not in COMPONENTS:
            raise ValueError("component %r does not reach the package"
                             % (component,))
    m = recognition(table)
    for targets, scores in clips:
        m.update(np.asarray(targets, dtype=int),
                 np.asarray(scores, dtype=np.float64))
        m.video_end()
    out = {}
    for component in components:
        _check_table(m.bank, m.num_class)
        got = m.compute_video_AP(component)
        out[component] = {"AP": np.asarray(got["AP"], dtype=np.float64),
                          "mAP": float(got["mAP"])}
    return out


def largest_difference(a, b):
    """The largest difference of two score dicts. inf when NaN differs."""
    worst = 0.0
    for component in COMPONENTS:
        x = np.append(a[component]["AP"], a[component]["mAP"])
        y = np.append(b[component]["AP"], b[component]["mAP"])
        if x.shape != y.shape or not np.array_equal(np.isnan(x),
                                                    np.isnan(y)):
            return float("inf")
        keep = ~np.isnan(x)
        if keep.any():
            worst = max(worst, float(np.abs(x[keep] - y[keep]).max()))
    return worst


# ------------------------------------------------------------ predictors

def targets(doc, frames, column):
    """`(len(frames), C)` int: 1 where a class holds at a frame.

    `frames` is `frame_eval.clip_frames`. `column` maps a triplet to its
    column. Two instances of one class in one frame give one 1.
    """
    truth = fe.frame_truth(doc)
    out = np.zeros((len(frames), len(column)), dtype=int)
    for r, (t, _) in enumerate(frames):
        for _, _, triplet in truth.get(t, []):
            out[r, column[triplet]] = 1
    return out


def frequency_scores(doc, frames, classes, prior):
    """The train count of each class whose two categories are at the frame.

    A class (s, p, o) scores `prior.by_pair[(s, o)][p]` at frame t when a
    track of category s and another track of category o both have a box at
    t, and 0 otherwise. `prior` is a `triplet_eval.TripletPrior` of the
    train clips.
    """
    category = dict((so["tid"], so["category"])
                    for so in doc.get("subject/objects", []))
    boxes = te._boxes_per_frame(doc)
    by_pair = {}
    for k, (s, p, o) in enumerate(classes):
        count = prior.by_pair.get((s, o), {}).get(p, 0)
        by_pair.setdefault((s, o), []).append((k, float(count)))
    out = np.zeros((len(frames), len(classes)))
    for r, (t, _) in enumerate(frames):
        tids = [tid for tid in boxes[t] if tid in category]
        pairs = set((category[a], category[b])
                    for a in tids for b in tids if a != b)
        for pair in pairs:
            for k, count in by_pair.get(pair, []):
                out[r, k] = count
    return out


def held_rows(rung, vocabulary):
    """`{clip: (keys, X, Y)}`: the probe rows of the test and val clips."""
    split, export, docs = rung["split"], rung["export"], rung["docs"]
    return dict((c, te.probe_rows(docs[c], export["clips"][c], export["P"],
                                  vocabulary, export["N"]))
                for c in split["test"] + split["val"])


def readout_rows(rung, vocabulary, route, train=None, held=None):
    """`{clip: (keys, scores)}` of one readout, on the test and val clips.

    The readouts of `triplet_eval.py`. `train` is `(X, Y)` of
    `triplet_eval.probe_matrices` on the train clips, and `held` is
    `held_rows`. A caller with several routes builds both once and gives
    them to each route. `ridge_readout`, `one_to_one` or
    `one_to_one_assignment` with `one_to_one_scores` gives the scores of
    `ridge`, `m1_cv` and `one_to_one`, fitted on the train rows. `m1_fit`
    fits `one_to_one` on the rows of the test clips. `fosae_any` counts the
    predicates on for a pair, with no name. `presence` gives 1 to each name
    of each pair.
    """
    split, export, docs = rung["split"], rung["export"], rung["docs"]
    P = export["P"]
    if train is None:
        train = te.probe_matrices(docs, export, split["train"],
                                  vocabulary)[:2]
    if held is None:
        held = held_rows(rung, vocabulary)
    X_train, Y_train = train
    clips = split["test"] + split["val"]
    X_eval = np.vstack([held[c][1] for c in clips] + [np.zeros((0, P))])
    if route == "ridge":
        scores, _ = te.ridge_readout(X_train, Y_train, X_eval)
    elif route in ("m1_cv", "m1_fit", "one_to_one"):
        if route == "m1_cv":
            names, agreement = te.one_to_one(X_train, Y_train)
        elif route == "m1_fit":
            X_test = np.vstack([held[c][1] for c in split["test"]]
                               + [np.zeros((0, P))])
            Y_test = np.vstack([held[c][2] for c in split["test"]]
                               + [np.zeros((0, len(vocabulary)))])
            names, agreement = te.one_to_one(X_test, Y_test)
        else:
            names, agreement = te.one_to_one_assignment(X_train, Y_train)
        scores, _ = te.one_to_one_scores(X_eval, names, agreement,
                                         len(vocabulary))
    elif route == "fosae_any":
        # No name: the score of every class is the number of predicates on
        # for the pair, so only the components i, t and it mean anything.
        scores = np.repeat((X_eval > 0).sum(axis=1, keepdims=True).astype(float),
                           len(vocabulary), axis=1)
    elif route == "presence":
        scores = np.ones((len(X_eval), len(vocabulary)))
    else:
        raise ValueError("unknown route %r" % (route,))
    out, lo = {}, 0
    for clip in clips:
        keys = held[clip][0]
        out[clip] = (keys, scores[lo:lo + len(keys)])
        lo += len(keys)
    return out


def probe_scores(doc, frames, keys, scores, vocabulary, column, floor):
    """The score of each class at each frame from one readout.

    The score of class (s, p, o) at t is the largest `scores[i, v]` over the
    rows i at t whose tracks have categories s and o, where
    `vocabulary[v] == p`. A class with no such row keeps `floor`.
    """
    category = dict((so["tid"], so["category"])
                    for so in doc.get("subject/objects", []))
    where = dict((t, r) for r, (t, _) in enumerate(frames))
    out = np.full((len(frames), len(column)), float(floor))
    for i, (t, s_tid, o_tid) in enumerate(keys):
        r = where.get(t)
        if r is None:
            continue
        for v, name in enumerate(vocabulary):
            k = column.get((category[s_tid], name, category[o_tid]))
            if k is not None and scores[i, v] > out[r, k]:
                out[r, k] = scores[i, v]
    return out


# ------------------------------------------------------------ the run

def run_dataset(spec, out_dir):
    """Score the six predictors on one rung and write `ivt_<name>.json`."""
    import ivtmetrics
    import sklearn
    rung = fe.load_rung(spec)
    name, split, docs = rung["name"], rung["split"], rung["docs"]
    classes = class_list(docs)
    table = class_table(classes)
    column = dict((c, k) for k, c in enumerate(classes))
    prior = te.TripletPrior()
    for clip in split["train"]:
        prior.count(docs[clip])
    vocabulary = sorted(prior.overall)
    train = te.probe_matrices(docs, rung["export"], split["train"],
                              vocabulary)[:2]
    held_probe = held_rows(rung, vocabulary)
    readouts = dict((route, readout_rows(rung, vocabulary, route, train,
                                         held_probe))
                    for route in ROUTES)
    floors = {}
    for route, rows in readouts.items():
        low = min([0.0] + [float(s.min()) for _, s in rows.values() if s.size])
        floors[route] = low - 1.0

    held = split["test"] + split["val"]
    frames = dict((c, fe.clip_frames(docs[c], rung["export"]["clips"][c]))
                  for c in held)
    truth = dict((c, targets(docs[c], frames[c], column)) for c in held)
    scores = {
        "perfect": dict((c, truth[c].astype(np.float64)) for c in held),
        "frequency": dict((c, frequency_scores(docs[c], frames[c], classes,
                                               prior)) for c in held),
    }
    for route, rows in readouts.items():
        scores[route] = dict(
            (c, probe_scores(docs[c], frames[c], rows[c][0], rows[c][1],
                             vocabulary, column, floors[route]))
            for c in held)

    rows_out = []
    for clipset in fe.CLIPSETS:
        clips = fe.members(split, clipset)
        for predictor in PREDICTORS:
            pairs = [(truth[c], scores[predictor][c]) for c in clips]
            package = package_scores(pairs, table)
            own = own_scores(pairs, table)
            diff = largest_difference(package, own)
            if predictor in NAMELESS:
                for scored in (package, own):
                    for component in WITH_PREDICATE:
                        scored[component] = {"AP": None, "mAP": None}
            rows_out.append({
                "clips": clipset, "predictor": predictor,
                "n_clips": len(clips),
                "n_frames": int(sum(len(frames[c]) for c in clips)),
                "package": package, "own": own,
                "largest_difference": diff, "agree": diff <= TOLERANCE})
    perfect = [r for r in rows_out if r["predictor"] == "perfect"]
    metrics = {
        "dataset": name,
        "package": {"ivtmetrics": ivtmetrics.__version__,
                    "scikit-learn": sklearn.__version__,
                    "numpy": np.__version__},
        "tolerance": TOLERANCE,
        "classes": [list(c) for c in classes],
        "components": dict((comp, int(len(np.unique(table[:, COLUMN[comp]]))))
                           for comp in COMPONENTS),
        "vocabulary": vocabulary,
        "floors": floors,
        "clips": dict((k, len(v)) for k, v in split.items()),
        "self_check": all(abs(r["own"][comp]["mAP"] - 1.0) <= TOLERANCE
                          for r in perfect for comp in COMPONENTS),
        "agree": all(r["agree"] for r in rows_out),
        "rows": rows_out,
    }
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(os.path.join(out_dir, "ivt_%s.json" % name), "w") as f:
        json.dump(fe.jsonable(metrics), f, indent=1, sort_keys=True,
                  allow_nan=False)
    return metrics


def markdown_table(out_dir):
    """One table: the package mAP of each component, test clips first."""
    out = ["| dataset | clips | predictor | " + " | ".join(COMPONENTS)
           + " | largest difference |",
           "|---|---|---|" + "---|" * len(COMPONENTS) + "---|"]
    for clipset in fe.CLIPSETS:
        for name in te.LADDER:
            path = os.path.join(out_dir, "ivt_%s.json" % name)
            if not os.path.exists(path):
                continue
            with open(path) as f:
                m = json.load(f)
            for r in m["rows"]:
                if r["clips"] != clipset:
                    continue
                cells = ["n/a" if r["package"][c]["mAP"] is None
                         else "%.4f" % r["package"][c]["mAP"]
                         for c in COMPONENTS]
                diff = r["largest_difference"]
                out.append("| %s | %s | %s | %s | %s |" % (
                    te.LABELS[name], clipset, r["predictor"],
                    " | ".join(cells),
                    "inf" if diff is None else "%.1e" % diff))
    if len(out) == 2:
        raise SystemExit("no ivt_<dataset>.json in %s" % out_dir)
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", choices=te.LADDER, help="the rung to score")
    ap.add_argument("--out", required=True,
                    help="the directory of the metrics files")
    ap.add_argument("--tables", action="store_true",
                    help="print the table from the metrics in --out")
    ap.add_argument("--export", help="a learned export; needs --run")
    ap.add_argument("--run", help="the training run folder of --export")
    ap.add_argument("--truth", help="a truth folder instead of the default")
    args = ap.parse_args(argv)
    if args.tables:
        print(markdown_table(args.out))
        return 0
    if not args.dataset:
        ap.error("--dataset is necessary to score a rung")
    spec = te.dataset_spec(args.dataset, export=args.export, run=args.run,
                           truth=args.truth)
    metrics = run_dataset(spec, args.out)
    for r in metrics["rows"]:
        print("%-4s %-8s %-10s %s  diff %.1e" % (
            te.LABELS[args.dataset], r["clips"], r["predictor"],
            "  ".join("%s n/a" % c if r["package"][c]["mAP"] is None
                      else "%s %.4f" % (c, r["package"][c]["mAP"])
                      for c in COMPONENTS), r["largest_difference"]))
    status = 0
    if not metrics["agree"]:
        print("AGREEMENT FAILED: the package and the own copy differ by "
              "more than 1e-9.", file=sys.stderr)
        status = 1
    if not metrics["self_check"]:
        print("SELF-CHECK FAILED: perfect is not 1.0 on each component.",
              file=sys.stderr)
        status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
