#!/usr/bin/env python3
"""ivtmetrics on the four rungs: the published package and an own numpy copy.

A class is one triplet and a frame is one sample. `package_scores` calls
`ivtmetrics.Recognition` 0.1.5 (CAMMA-public), and `own_scores` must agree
with it to 1e-9. The predictors are those of `triplet_eval.py`, plus
`fosae_any` and its baseline `presence`.
`recognition` gives the package a copy of `Disentangle.decompose` that
searches the class table once for each component, not once for each id
of each frame. The scores do not change, and VidVRD runs about 20 times
faster.
Each run scores three clip sets (`triplet_eval.CLIPSETS`): test, testval and
val. Use the val rows for a grid search and for the choice of a parameter,
and the test rows for the final table.

    .venv-local/bin/python metrics/ivt_eval.py --dataset se \\
        --out workbench/eval/triplet/<date>

numpy, scikit-learn 0.24.2 for the package, the standard library, Python 3.6.
"""

import argparse
import json
import os
import sys
import weakref

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from metrics import frame_eval as fe            # noqa: E402
from metrics import triplet_eval as te          # noqa: E402

# The components of the package: i subject, v predicate, t object.
COMPONENTS = ("ivt", "i", "v", "t", "iv", "it")
COLUMN = {"ivt": 0, "i": 1, "v": 2, "t": 3, "iv": 4, "it": 5}
ROUTES = ("ridge", "m1_cv", "m1_fit", "one_to_one", "jaccard_1to1",
          "fosae_any", "presence")
PREDICTORS = ("perfect", "frequency") + ROUTES
NAMELESS = ("fosae_any", "presence")   # predictors with no predicate name
WITH_PREDICATE = ("ivt", "v", "iv")     # null in the JSON for NAMELESS
TOLERANCE = 1e-9


# class table

def class_list(docs):
    """The sorted triplets of every true instance of every clip."""
    found = set()
    for doc in docs.values():
        for inst in te.relation_instances(doc):
            found.add(tuple(inst["triplet"]))
    return sorted(found)


def class_table(classes):
    """The `bank` of the package: one row for each class, with the ids of
    class, subject, predicate, object, (subject, predicate) and (subject,
    object). An id is the rank of the value in its column."""
    keys = (lambda c: c[0], lambda c: c[1], lambda c: c[2],
            lambda c: (c[0], c[1]), lambda c: (c[0], c[2]))
    table = np.zeros((len(classes), 6), dtype=int)
    table[:, 0] = np.arange(len(classes))
    for j, key in enumerate(keys):
        values = sorted(set(key(c) for c in classes))
        if len(values) < 2:
            # The package raises TypeError on a component with one class.
            raise SystemExit("component %s has %d class; the package fails "
                             "on one" % (COMPONENTS[j + 1], len(values)))
        rank = dict((v, k) for k, v in enumerate(values))
        table[:, j + 1] = [rank[key(c)] for c in classes]
    return table


def _check_table(table, num_class):
    """Assert the table shape: the package finds columns by position only."""
    table = np.asarray(table)
    assert table.shape == (num_class, 6), \
        "class table %s, expected (%d, 6)" % (table.shape, num_class)
    assert np.array_equal(table[:, 0], np.arange(num_class)), \
        "column 0 of the class table is not 0 .. num_class - 1"


# the own copy

def component_matrix(values, table, component):
    """The columns of a component: the largest value of the classes of each
    id, in sorted id order, as `Disentangle.decompose` does."""
    if component not in COLUMN:
        raise ValueError("unknown component %r" % (component,))
    values = np.asarray(values)
    if component == "ivt":
        return values
    ids = np.asarray(table)[:, COLUMN[component]]
    return np.stack([values[:, ids == k].max(axis=1)
                     for k in np.unique(ids)], axis=1)


def clip_component_aps(targets, scores, table):
    """`{component: [AP of each column]}` of one clip."""
    out = {}
    for component in COMPONENTS:
        truth = component_matrix(targets, table, component)
        score = component_matrix(scores, table, component)
        out[component] = [fe.average_precision(truth[:, k], score[:, k])
                          for k in range(truth.shape[1])]
    return out


def mean_aps(per_clip):
    """`{component: {"AP", "mAP"}}` from a list of `clip_component_aps`: the
    NaN-mean over the clips, then over the columns."""
    out = {}
    for component in COMPONENTS:
        aps = np.array([clip[component] for clip in per_clip],
                       dtype=np.float64)
        ap = np.array([fe.mean_skip_nan(aps[:, k])
                       for k in range(aps.shape[1])])
        out[component] = {"AP": ap, "mAP": fe.mean_skip_nan(ap)}
    return out


def own_scores(clips, table):
    """`{component: {"AP", "mAP"}}` in numpy, by the rule of the package.
    `clips` is a list of `(targets, scores)`, one for each clip."""
    _check_table(table, len(table))
    return mean_aps([clip_component_aps(targets, scores, table)
                     for targets, scores in clips])


# the package

def recognition(table):
    """`ivtmetrics.Recognition` with the class table as its `bank`. The
    constructor changes the numpy error state, so the old state goes back.
    `decompose` is the copy of `_decompose_once`, for speed."""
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
    The copy holds `m` by a weak reference. A strong one makes a reference
    cycle, and the arrays of `m` then stay in memory until the cycle
    collector runs.

    ivtmetrics is Copyright (c) 2022, Research Group CAMMA, under the BSD
    2-Clause licence. `THIRD_PARTY.md` (sections 3 and 7) holds the notice
    and the licence text.
    """
    owner, bank, groups = weakref.ref(m), m.bank, {}

    def decompose(inputs, component):
        assert owner().bank is bank, "the class table changed after the search"
        if component not in groups:
            column = bank[:, COLUMN[component]]
            groups[component] = [
                np.array([i for i, x in enumerate(column) if x == idx],
                         dtype=np.intp)
                for idx in sorted(np.unique(column))]
        return [np.max(np.array(inputs[same_class]))
                for same_class in groups[component]]
    return decompose


def pooled_aps(clips, table):
    """`{component: {"AP", "mAP"}}` of every clip joined into one pass.

    Each column gets one AP over the rows of every clip, not the mean of
    the per-clip AP: `clip_component_aps` of the one joined pass, with the
    mean of its own `mean_skip_nan`. This is the own copy of
    `Recognition.compute_global_AP`.
    """
    _check_table(table, len(table))
    n = len(table)
    targets = np.vstack([np.asarray(t, dtype=np.float64) for t, _ in clips]
                        + [np.zeros((0, n))])
    scores = np.vstack([np.asarray(s, dtype=np.float64) for _, s in clips]
                       + [np.zeros((0, n))])
    pooled = clip_component_aps(targets, scores, table)
    return dict((component, {"AP": np.asarray(ap, dtype=np.float64),
                             "mAP": fe.mean_skip_nan(ap)})
               for component, ap in pooled.items())


def _package_pass(clips, table, method, components=COMPONENTS):
    """`{component: {"AP", "mAP"}}` from one `Recognition` pass: every clip
    through `update` and `video_end`, then `method` ("compute_video_AP",
    the per-clip pass, or "compute_global_AP", the pooled pass)."""
    for component in components:
        if component not in COMPONENTS:
            # compute_video_AP("vt") or compute_global_AP("vt") calls
            # sys.exit.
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
        got = getattr(m, method)(component)
        out[component] = {"AP": np.asarray(got["AP"], dtype=np.float64),
                          "mAP": float(got["mAP"])}
    return out


def package_pooled_scores(clips, table, components=COMPONENTS):
    """`{component: {"AP", "mAP"}}` from `Recognition.compute_global_AP`:
    the package's own pooled pass over every clip joined."""
    return _package_pass(clips, table, "compute_global_AP", components)


def package_scores(clips, table, components=COMPONENTS):
    """`{component: {"AP", "mAP"}}` from `Recognition.compute_video_AP`."""
    return _package_pass(clips, table, "compute_video_AP", components)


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


# predictors

def targets(doc, frames, column):
    """`(frames, classes)` int: 1 where a class holds at a frame. `column`
    maps a triplet to its column."""
    truth = fe.frame_truth(doc)
    out = np.zeros((len(frames), len(column)), dtype=int)
    for r, (t, _) in enumerate(frames):
        for _, _, triplet in truth.get(t, []):
            out[r, column[triplet]] = 1
    return out


def frequency_scores(doc, frames, classes, prior):
    """The train count of class (s, p, o) at each frame where a track of
    category s and another of category o have a box, else 0."""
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
    split = rung["split"]
    return te.held_rows(rung["docs"], rung["export"],
                        split["test"] + split["val"], vocabulary)


def readout_rows(rung, vocabulary, route, train=None, held=None,
                 fit="test"):
    """`{clip: (keys, scores)}` of one readout on the test and val clips.

    The readouts are those of `triplet_eval.readout_scores`. `fosae_any`
    counts the predicates on for a pair, and `presence` gives 1 to each name.
    `train` and `held` save work when a caller scores several routes. `fit`
    "val" fits `m1_fit` on the val clips, for the clip set val.
    """
    split, export, docs = rung["split"], rung["export"], rung["docs"]
    P = export["P"]
    if train is None:
        train = te.probe_matrices(docs, export, split["train"],
                                  vocabulary)[:2]
    if held is None:
        held = held_rows(rung, vocabulary)
    clips = split["test"] + split["val"]
    X_eval = np.vstack([held[c][1] for c in clips] + [np.zeros((0, P))])
    if route == "fosae_any":
        # With no name, only the components i, t and it mean anything.
        scores = np.repeat((X_eval > 0).sum(axis=1, keepdims=True).astype(float),
                           len(vocabulary), axis=1)
    elif route == "presence":
        scores = np.ones((len(X_eval), len(vocabulary)))
    else:
        Y_eval = np.vstack([held[c][2] for c in clips]
                           + [np.zeros((0, len(vocabulary)))])
        n_test = sum(len(held[c][0]) for c in split["test"])
        scores = te.readout_scores(route, train, (X_eval, Y_eval), n_test,
                                   fit=fit)[0]
    out, lo = {}, 0
    for clip in clips:
        keys = held[clip][0]
        out[clip] = (keys, scores[lo:lo + len(keys)])
        lo += len(keys)
    return out


def probe_scores(doc, frames, keys, scores, vocabulary, column, floor):
    """The score of class (s, p, o) at frame t: the largest readout score
    of name p over the rows at t with categories s and o, else `floor`."""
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


# the fact predictor (interface C2)

def fact_pair_scores(docs, fact_export, frames, vocabulary, column,
                     floor=0.0):
    """`{clip: scores}` of the class table, from the fact rows of
    `te.fact_rows`: the same mapping as `probe_scores`, with the fact
    predictor's own vocabulary and a floor of 0.0.

    `frames` is `{clip: [(t, row)]}` of the learned export, the same
    frame list that `truth` uses: row r of the result means frame r of
    `frames[clip]`, whatever frames the fact export itself holds.
    """
    te.require_clips(fact_export, frames)
    out = {}
    for clip, clip_frames in frames.items():
        doc = docs[clip]
        keys, scores = te.fact_rows(doc, fact_export["clips"][clip],
                                    fact_export["vocabulary"],
                                    fact_export["num_objs"])
        out[clip] = probe_scores(doc, clip_frames, keys, scores,
                                 vocabulary, column, floor)
    return out


def fact_pair_block(docs, truth, split, classes, table, column, frames,
                    fact_export):
    """`{"test", "testval", "val"}` package and own pair AP of the fact
    predictor on `fact_export`, the layout of `te.read_fact_export`, per-clip
    and pooled. `frames` is the learned export's frame list of each held
    clip, the row order of `truth` (see `fact_pair_scores`). A split with no
    val clip has no `val` key."""
    held = split["test"] + split["val"]
    scores = fact_pair_scores(docs, fact_export, frames,
                              fact_export["vocabulary"], column)
    aps = dict((c, clip_component_aps(truth[c], scores[c], table))
               for c in held)
    out = {}
    for clipset in te.active_clipsets(split, lambda c: bool(truth[c].any())):
        clips = fe.members(split, clipset)
        pairs = [(truth[c], scores[c]) for c in clips]
        package = package_scores(pairs, table)
        own = mean_aps([aps[c] for c in clips])
        diff = largest_difference(package, own)
        pooled_package = package_pooled_scores(pairs, table)
        pooled_own = pooled_aps(pairs, table)
        pooled_diff = largest_difference(pooled_package, pooled_own)
        out[clipset] = {
            "package": package, "own": own,
            "largest_difference": diff, "agree": diff <= TOLERANCE,
            "pooled": {"package": pooled_package, "own": pooled_own,
                      "largest_difference": pooled_diff,
                      "agree": pooled_diff <= TOLERANCE}}
    return out


# the run

def run_dataset(spec, out_dir, fact_export=None):
    """Score the six predictors on one rung and write `ivt_<name>.json`.
    `fact_export`, a path in the layout of `te.read_fact_export`, adds the
    `fact` key, pair AP from the fact rows. `fact_check` scores the
    unchanged oracle of `spec["truth"]` by the same predictor."""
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

    # The test clips are part of testval, so each clip AP is computed once.
    _check_table(table, len(table))
    aps = dict((predictor, dict(
        (c, clip_component_aps(truth[c], scores[predictor][c], table))
        for c in held)) for predictor in PREDICTORS)
    # The clip set val has its own m1_fit, fitted on the val clips, so that
    # no test clip enters a score of val. The other routes fit on train.
    clipsets = te.active_clipsets(split, lambda c: bool(truth[c].any()))
    val_skipped = (te.VAL_SKIPPED if split["val"] and "val" not in clipsets
                   else None)
    val_fit_scores = val_fit_aps = None
    if "val" in clipsets:
        fitted = readout_rows(rung, vocabulary, "m1_fit", train, held_probe,
                              fit="val")
        low = min([0.0] + [float(s.min()) for _, s in fitted.values()
                           if s.size])
        val_fit_scores = dict(
            (c, probe_scores(docs[c], frames[c], fitted[c][0], fitted[c][1],
                             vocabulary, column, low - 1.0))
            for c in split["val"])
        val_fit_aps = dict(
            (c, clip_component_aps(truth[c], val_fit_scores[c], table))
            for c in split["val"])
    rows_out = []
    for clipset in clipsets:
        clips = fe.members(split, clipset)
        for predictor in PREDICTORS:
            fitted_on_val = clipset == "val" and predictor == "m1_fit"
            by_clip = val_fit_scores if fitted_on_val else scores[predictor]
            ap_of = val_fit_aps if fitted_on_val else aps[predictor]
            pairs = [(truth[c], by_clip[c]) for c in clips]
            package = package_scores(pairs, table)
            own = mean_aps([ap_of[c] for c in clips])
            diff = largest_difference(package, own)
            pooled_package = package_pooled_scores(pairs, table)
            pooled_own = pooled_aps(pairs, table)
            pooled_diff = largest_difference(pooled_package, pooled_own)
            if predictor in NAMELESS:
                for scored in (package, own, pooled_package, pooled_own):
                    for component in WITH_PREDICATE:
                        scored[component] = {"AP": None, "mAP": None}
            rows_out.append({
                "clips": clipset, "predictor": predictor,
                "n_clips": len(clips),
                "n_frames": int(sum(len(frames[c]) for c in clips)),
                "package": package, "own": own,
                "largest_difference": diff, "agree": diff <= TOLERANCE,
                "pooled": {"package": pooled_package, "own": pooled_own,
                          "largest_difference": pooled_diff,
                          "agree": pooled_diff <= TOLERANCE}})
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
        "agree": all(r["agree"] and r["pooled"]["agree"] for r in rows_out),
        "rows": rows_out,
    }
    if val_skipped:
        metrics["val_skipped"] = val_skipped
    if fact_export:
        from planner import oracle_source
        metrics["fact"] = fact_pair_block(
            docs, truth, split, classes, table, column, frames,
            te.read_fact_export(fact_export))
        check_path = os.path.join(out_dir, "oracle_check_%s.npz" % name)
        oracle_source.build(spec["truth"], spec["export"], check_path,
                            num_objs=rung["export"]["N"])
        metrics["fact_check"] = fact_pair_block(
            docs, truth, split, classes, table, column, frames,
            te.read_fact_export(check_path))
        metrics["agree"] = metrics["agree"] and all(
            b["agree"] and b["pooled"]["agree"]
            for key in ("fact", "fact_check")
            for b in metrics[key].values())
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(os.path.join(out_dir, "ivt_%s.json" % name), "w") as f:
        json.dump(fe.jsonable(metrics), f, indent=1, sort_keys=True,
                  allow_nan=False)
    return metrics


def markdown_table(out_dir):
    """One table: the package mAP of each component, test clips first, with
    the pooled value of `it` beside the per-clip value."""
    out = ["| dataset | clips | predictor | " + " | ".join(COMPONENTS)
           + " | it pooled | largest difference |",
           "|---|---|---|" + "---|" * len(COMPONENTS) + "---|---|"]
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
                pooled = (r.get("pooled") or {}).get("package", {}).get("it")
                pooled_it = None if pooled is None else pooled["mAP"]
                diff = r["largest_difference"]
                out.append("| %s | %s | %s | %s | %s | %s |" % (
                    te.LABELS[name], clipset, r["predictor"],
                    " | ".join(cells),
                    "n/a" if pooled_it is None else "%.4f" % pooled_it,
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
    ap.add_argument("--fact-export",
                    help="a fact-space export, the layout of "
                    "te.read_fact_export; needs --run")
    args = ap.parse_args(argv)
    if args.tables:
        print(markdown_table(args.out))
        return 0
    if not args.dataset:
        ap.error("--dataset is necessary to score a rung")
    if args.fact_export and not args.run:
        ap.error("--fact-export needs --run")
    spec = te.dataset_spec(args.dataset, export=args.export, run=args.run,
                           truth=args.truth)
    metrics = run_dataset(spec, args.out, fact_export=args.fact_export)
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
