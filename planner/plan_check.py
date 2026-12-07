#!/usr/bin/env python3
"""Decode the states of each plan and judge it valid and optimal.

This is the "valid" and "optimal" of Latplan found/valid/optimal (ama3-planner).
A plan is valid when it was found and every decoded state and transition passes
the four rules of `planner/plan_validity.py`. The step bound comes from the true
boxes of neighbouring train frames. The ceiling applies the same rules to the
real window of each task. We assume that the optimal length is the oracle blind
plan length of the same setup and task. A valid plan that is not longer is
optimal. Oracle plans cannot be decoded, so their valid value is None.

    venv/bin/python -m planner.plan_check check PLANS.json RUN_DIR EXPORT.npz
    .venv-local/bin/python -m planner.plan_check table OUT_STEM \\
        learned_rep1=A_checked.json,B_checked.json random_seed0=C_checked.json oracle=D.json

`check` needs TensorFlow 1.15 (`venv`), so it runs in a job
(`runs/eval/plan_check.sbatch`). `table` needs numpy only.

A plan file of the clip set val (`plans_<ds>_<source>_val.json`) goes through
`check` and `table` like the others. The bound comes from the train clips
only. `merge` and `table` stop when a val file meets a file of another clip
set, so that one table never mixes validation tasks and test tasks.
"""

import argparse
import json
import os

import numpy as np

from metrics.sources import GT_SOURCES, clip_transitions, read_split, row_split
from planner.plan_score import score_window
from planner.plan_validity import motion_model, plan_validity
from planner.windows import extract_intermediate_states, linear_interp_bboxes

RULES = ("teleport", "flicker", "malformed", "offcanvas")
CANVAS = (300, 200)  # width, height, as in planner/plan_validity.py
# These sources have no decoder: their plans go to table as they are.
NO_DECODER_SOURCES = ("oracle",) + GT_SOURCES


def motion_bound(gt_boxes, frame_ids, split):
    """The motion model of the true steps between neighbouring train frames.

    The bound is the largest train step, so that every true train step
    passes. A zero row after each step keeps the steps apart.
    """
    pre, suc = clip_transitions(frame_ids)
    train = np.asarray(split)[pre] == "train"
    pre, suc = pre[train], suc[train]
    b = np.asarray(gt_boxes, dtype=np.float64)
    steps = np.stack([b[pre], b[suc], np.zeros_like(b[pre])], axis=1)
    return motion_model(steps.reshape((-1,) + b.shape[1:]), percentile=100.0)


def violations(boxes, model, canvas=CANVAS):
    """The number of violations of each rule in a sequence of boxes."""
    r = plan_validity(boxes, model, width=canvas[0], height=canvas[1])
    scored = {"teleport": r["n_steps_scored"], "flicker": r["n_steps_scored"],
              "malformed": r["n_cells_scored"], "offcanvas": r["n_cells_scored"]}
    return dict((k, int(round((r[k + "_rate"] or 0.0) * scored[k])))
                for k in RULES)


def passes(boxes, model, canvas=CANVAS):
    """True when the boxes break no rule."""
    return not any(violations(boxes, model, canvas).values())


def decoder_of_distinct(sequences, decode):
    """A function from a state sequence to its boxes.

    It decodes each distinct state once, in one call of `decode`.
    """
    states = np.unique(np.vstack(sequences).astype(np.int8), axis=0)
    boxes = np.asarray(decode(states), dtype=np.float64)
    row = dict((s.tobytes(), n) for n, s in enumerate(states))
    return lambda seq: boxes[[row[s.tobytes()] for s in np.asarray(seq, np.int8)]]


def real_ceiling(windows, gt_boxes, latents, boxes_of, model, canvas=CANVAS):
    """For each rule, the share of real windows that pass, decoded and true.

    `windows` holds `(rule, row_i, row_j)` triples.
    """
    out = {}
    for rule, i, j in windows:
        c = out.setdefault(rule, {"windows": 0, "decoded": 0, "truth": 0})
        c["windows"] += 1
        c["decoded"] += passes(boxes_of(latents[i:j + 1]), model, canvas)
        c["truth"] += passes(gt_boxes[i:j + 1], model, canvas)
    for c in out.values():
        c["decoded"] /= float(c["windows"])
        c["truth"] /= float(c["windows"])
    return out


def _no_steps():
    return {"mse": None, "iou": None, "baseline_mse": None, "ratio": None,
            "count": 0, "object_frames": 0, "per_frame_mse": [],
            "per_frame_iou": [], "resample_free": None}


def step_errors(plan_boxes, real_boxes, matching="hungarian"):
    """The box error of the plan against the real window, step by step.

    `plan_boxes` holds the decoded boxes of every plan state, start, each
    interior state and goal, shape `(plan_length + 1, n_objs, 4)`.
    `real_boxes` holds the true boxes of the rows i to j of the export,
    shape `(j - i + 1, n_objs, 4)`.

    `windows.extract_intermediate_states` resamples the plan states to the
    number of real intermediate frames. `plan_score.score_window` matches
    the slots once across those frames, with a Hungarian assignment, and
    uses that one match for both the box MSE and the IoU.

    `score_window` takes the real start and goal boxes as its `endpoints`
    argument. An object absent from either box takes no part in any frame
    of the window, so the straight-line baseline is never drawn from the
    origin. A slot with no true box at a frame does not enter the mean
    either. This follows the rule of `plan_score.bbox_mse`.

    The result carries the MSE of the straight line between the real start
    and goal boxes. It carries the ratio of the plan error to that line.

    It also carries the per-frame MSE and the per-frame IoU that
    `score_window` returns. The count of real intermediate frames is
    `count`. The count of object-frames that entered the mean is
    `object_frames`. `resample_free` is true when the plan supplied
    exactly as many interior states as the window needed.

    A window with no intermediate frame has nothing to score. It gives
    None values and a count of 0. A plan of length 1 has no interior state
    of its own, so it resamples its start state across every intermediate
    step instead. The error this gives shows the gap against the real
    motion rather than hiding it.
    """
    plan_boxes = np.asarray(plan_boxes, dtype=np.float64)
    real_boxes = np.asarray(real_boxes, dtype=np.float64)
    n_intermediate = len(real_boxes) - 2
    if n_intermediate <= 0:
        return _no_steps()

    n_objs = real_boxes.shape[1]
    flat = plan_boxes.reshape(len(plan_boxes), -1)
    interior, resample_free = extract_intermediate_states(flat, n_intermediate)
    interior = interior.reshape(n_intermediate, n_objs, 4)

    real_intermediate = real_boxes[1:-1]
    baseline = linear_interp_bboxes(real_boxes[0], real_boxes[-1],
                                    n_intermediate)

    scored = score_window(interior, real_intermediate, baseline_trace=baseline,
                          matching=matching,
                          endpoints=(real_boxes[0], real_boxes[-1]))
    planner = scored["planner"]
    n_frames = len(planner["per_frame_mse"])
    object_frames = n_frames * n_objs - planner["skipped_absent"]
    return {"mse": planner["mean_mse"],
            "iou": scored["planner_iou"]["mean_iou"],
            "baseline_mse": scored["baseline_linear"]["mean_mse"],
            "ratio": scored["mse_ratio"],
            "count": n_intermediate,
            "object_frames": object_frames,
            "per_frame_mse": planner["per_frame_mse"],
            "per_frame_iou": scored["planner_iou"]["per_frame_iou"],
            "resample_free": bool(resample_free)}


def check(plans, traces, export, split_of_clip, decode, canvas=CANVAS):
    """Add `valid`, `violations` and `steps` to each record, and the ceiling.

    `decode` maps latents `(n, n_bits)` to boxes `(n, N, 4)`. `steps` holds
    the result of `step_errors`, matched against the true boxes of rows i
    to j of the window. It is `None` for a plan not found.
    """
    frame_ids = [str(f) for f in export["frame_ids"]]
    gt = np.asarray(export["gt_boxes"], dtype=np.float64)
    latents = np.asarray(export["latents"], dtype=np.int8)
    model = motion_bound(gt, frame_ids, row_split(frame_ids, split_of_clip))
    records = plans["records"]
    found = dict((r["trace"], np.asarray(traces[r["trace"]]))
                 for r in records if r["found"])
    windows = sorted(set((r["rule"], r["row_i"], r["row_j"]) for r in records))
    boxes_of = decoder_of_distinct(
        list(found.values()) + [latents[i:j + 1] for _, i, j in windows], decode)
    for r in records:
        if r["found"]:
            boxes = boxes_of(found[r["trace"]])
            v = violations(boxes, model, canvas)
            r.update(valid=not any(v.values()), violations=v,
                    steps=step_errors(boxes, gt[r["row_i"]:r["row_j"] + 1]))
        else:
            r.update(valid=False, violations=None, steps=None)
    return dict(plans, records=records, motion_model=model,
                ceiling=real_ceiling(windows, gt, latents, boxes_of, model, canvas))


def task_key(r):
    return (r["setup"], r["rule"], r["clip"], r["i"], r["j"])


def oracle_lengths(records):
    """The blind plan length of each oracle task that has a plan. A start
    equal to the goal is no plan, so it gives no length."""
    return dict((task_key(r), r["plan_length"]) for r in records
                if r["planner"] == "blind" and r["found"]
                and r.get("reason") != "start_is_goal")


def optimal(record, lengths):
    """Valid and no longer than the oracle plan. None without an oracle length."""
    best = lengths.get(task_key(record))
    if best is None or record.get("valid") is None:
        return None
    return bool(record["valid"] and record["plan_length"] <= best)


def _share(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _apart(values, same):
    """Each value, False where the start equals the goal, None kept."""
    return [None if v is None else (v and not s) for v, s in zip(values, same)]


def _steps_summary(rs):
    """`_steps_summary` reports the median and mean MSE, the median ratio
    and the mean IoU of a group of records. It also reports the number of
    plans and the number of ratios behind those numbers.

    A record with no `steps` result takes no part. `_steps_summary` filters
    the MSE, the ratio and the IoU on their own value being None. One can
    be missing from a record while the other two are not.
    """
    mse = [r["steps"]["mse"] for r in rs
          if r.get("steps") and r["steps"]["mse"] is not None]
    ratio = [r["steps"]["ratio"] for r in rs
            if r.get("steps") and r["steps"]["ratio"] is not None]
    iou = [r["steps"]["iou"] for r in rs
          if r.get("steps") and r["steps"]["iou"] is not None]
    return {"median_mse": float(np.median(mse)) if mse else None,
            "mean_mse": float(np.mean(mse)) if mse else None,
            "median_ratio": float(np.median(ratio)) if ratio else None,
            "mean_iou": float(np.mean(iou)) if iou else None,
            "n_plans": len(mse),
            "n_ratio": len(ratio)}


def summary(results_by_source):
    """The found, valid and optimal shares by rule, setup, planner and source.

    The source named `oracle` gives the optimal lengths. A task whose start
    equals its goal in a source counts apart, not as found, valid or optimal.
    `steps` adds the box-error summary of `_steps_summary`.
    """
    oracle = results_by_source.get("oracle", {"records": []})["records"]
    lengths = oracle_lengths(oracle)
    groups = {}
    for source, result in results_by_source.items():
        for r in result["records"]:
            key = (r["rule"], r["setup"], r["planner"], source)
            groups.setdefault(key, []).append(r)
    rows = []
    for (rule, setup, planner, source), rs in sorted(groups.items()):
        oracle_source = source == "oracle"
        same = [r.get("reason") == "start_is_goal" for r in rs]
        rows.append({
            "rule": rule, "setup": setup, "planner": planner, "source": source,
            "tasks": len(rs), "start_is_goal": sum(same),
            "found": _share(_apart([r["found"] for r in rs], same)),
            "valid": None if oracle_source else _share(
                _apart([r.get("valid") for r in rs], same)),
            "optimal": None if oracle_source else _share(
                _apart([optimal(r, lengths) for r in rs], same)),
            "steps": _steps_summary(rs)})
    return rows


def _num(x):
    return "n/a" if x is None else "%.2f" % x


def table(results_by_source):
    """The summary and the ceiling of each source as Markdown."""
    out = ["| rule | setup | planner | source | tasks | start is goal | found | valid | optimal |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in summary(results_by_source):
        out.append("| %s | %s | %s | %s | %d | %d | %s | %s | %s |" % (
            r["rule"], r["setup"], r["planner"], r["source"], r["tasks"],
            r["start_is_goal"], _num(r["found"]), _num(r["valid"]),
            _num(r["optimal"])))
    out += ["", "Ceiling: the share of real windows that pass every rule.", "",
            "| rule | source | windows | decoded boxes | true boxes |",
            "|---|---|---|---|---|"]
    for source, result in sorted(results_by_source.items()):
        for rule, c in sorted(result.get("ceiling", {}).items()):
            out.append("| %s | %s | %d | %s | %s |" % (
                rule, source, c["windows"], _num(c["decoded"]), _num(c["truth"])))
    return "\n".join(out) + "\n"


def source_of(plans_path):
    """The source of a `plans_<ds>_<source>[_seedN]_<clips>.json` file.

    `gt_values` and `gt_objects` carry an underscore of their own, so they
    need both words, not the word at a fixed position.
    """
    parts = os.path.basename(plans_path).split("_")
    if len(parts) > 3:
        two_words = parts[2] + "_" + parts[3]
        if two_words in GT_SOURCES:
            return two_words
    return parts[2]


def _stop_on_mixed_clip_sets(found):
    """Stop when the plan files of the clip set val meet another clip set.

    `found` is a list of `(name, task_splits)`, where `task_splits` is None
    for a file with no such key. A table must not mix validation tasks with
    test tasks. Files of the older clip sets keep their old behavior.
    """
    if any(s == ["val"] for _, s in found) and \
            any(s != ["val"] for _, s in found):
        raise SystemExit("the plan files hold more than one clip set, and "
                         "one of them is val: %s" % ", ".join(
                             "%s %s" % (n, s) for n, s in found))


def merge(paths):
    """One result from the plan files of one source. The ceiling of a rule
    depends on its tasks only, so the first file with that rule gives it.
    The result keeps `task_splits` of the files. A file of the clip set val
    cannot join a file of another clip set."""
    out = {"records": []}
    found = []
    for path in paths:
        with open(path) as f:
            doc = json.load(f)
        found.append((os.path.basename(path), doc.get("task_splits")))
        out["records"] += doc["records"]
        for rule, c in doc.get("ceiling", {}).items():
            out.setdefault("ceiling", {}).setdefault(rule, c)
    _stop_on_mixed_clip_sets(found)
    if found and found[0][1] is not None:
        out["task_splits"] = found[0][1]
    return out


def _write(stem, doc, md):
    with open(stem + ".json", "w") as f:
        json.dump(doc, f, indent=1)
    with open(stem + ".md", "w") as f:
        f.write(md)
    print("wrote %s.json and %s.md" % (stem, stem))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command")
    c = sub.add_parser("check", help="decode and judge the plans of one source")
    c.add_argument("plans")
    c.add_argument("run_dir")
    c.add_argument("export")
    c.add_argument("--canvas", default="%dx%d" % CANVAS, help="WxH of the boxes")
    t = sub.add_parser("table", help="the table of several checked sources")
    t.add_argument("out_stem")
    t.add_argument("sources", nargs="+",
                   help="NAME=PATH[,PATH...], one source named oracle")
    a = ap.parse_args(argv)
    if a.command == "check":
        source = source_of(a.plans)
        if source in NO_DECODER_SOURCES:
            raise SystemExit("%s states cannot be decoded: give its plans "
                             "to table as they are" % source)
        from model.latents.decode_any import decode_boxes, load_decoder
        net = load_decoder(a.run_dir)
        with open(a.plans) as f:
            plans = json.load(f)
        traces = np.load(a.plans[:-len(".json")] + "_traces.npz")
        canvas = tuple(int(v) for v in a.canvas.lower().split("x"))
        result = check(plans, traces, np.load(a.export), read_split(a.run_dir),
                       lambda z: decode_boxes(net, z), canvas)
        stem = a.plans[:-len(".json")] + "_checked"
        _write(stem, result, table({source_of(a.plans): result}))
    elif a.command == "table":
        results = {}
        for item in a.sources:
            name, paths = item.split("=", 1)
            results[name] = merge(paths.split(","))
        _stop_on_mixed_clip_sets(
            [(n, r.get("task_splits")) for n, r in sorted(results.items())])
        ceilings = dict((n, r["ceiling"]) for n, r in results.items()
                        if "ceiling" in r)
        _write(a.out_stem, {"rows": summary(results), "ceiling": ceilings},
               table(results))
    else:
        ap.error("give check or table")


if __name__ == "__main__":
    main()
