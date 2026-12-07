#!/usr/bin/env python3
"""Successor prediction on the sources of one dataset, as JSON and a table.

Each learned export comes with the run folder that holds its split. The
random sources come from the first export, one per seed. An oracle export
holds the rows of the first export. Every run adds a hypercube control and
the no-change prediction. The method is in `successor.py`::

    .venv-local/bin/python metrics/successor_run.py --dataset se \\
        --pair EXPORT.npz RUN_DIR [--pair EXPORT.npz RUN_DIR ...] \\
        [--oracle ORACLE.npz] [--det] [--clips test|val] \\
        --out workbench/eval/successor/<date>/

With `--clips val`, the job scores the validation transitions and writes
`successor_<dataset>_val.json`. The effects still come from the train
transitions. The rows then hold no `result_test_val`, because that result
also uses the test clips. In a val run, the keys `test_transitions` and
`test_known` of the counts name the scored transitions, the validation ones.
The hypercube control scores its held-out part as val.
"""

import argparse
import json
import os

import numpy as np

from metrics import successor as sp
from metrics.action_labels import labels_for
from metrics.liveness import distinct_latents
from metrics.sources import GT_SOURCES, SEEDS, clip_of, frame_of, \
    load_oracle_source, load_source, read_split, row_split

# random: uniform bits. R1: bits at the learned rate. R2: rows shuffled per clip.
RANDOM_SOURCES = ("random", "R1", "R2")
# The clip sets that a run can score: test for the final table, val for the
# grid search and the choice of a parameter.
CLIP_CHOICES = ("test", "val")


def _dead(latents):
    """True when the rows hold one distinct latent or none (`liveness.py`)."""
    return distinct_latents(latents) <= 1


def _segments(frame_ids):
    """The key `<clip>#<segment>` of each row, so that no transition crosses
    a frame gap. The segment number starts at 0 and grows at each gap."""
    out, before, segment = [], None, 0
    for fid in frame_ids:
        clip, t = clip_of(fid), frame_of(fid)
        if before is None or before[0] != clip:
            segment = 0
        elif t - before[1] != 1:
            segment += 1
        out.append("%s#%d" % (clip, segment))
        before = (clip, t)
    return out


def _det(latents, frame_ids, split, clips="test"):
    """The determinism (Det) of `m6_determinism.py` on the rows of the clip
    set `clips` (test or val), split at the frame gaps. A diagnostic only."""
    from metrics.m6_determinism import analyse
    rows = np.where(split == clips)[0]
    clips = _segments([frame_ids[i] for i in rows])
    return analyse(np.asarray(latents)[rows], clips).get("determinism")


def _rows(source, tag, latents, frame_ids, labels, split, units, rules, det,
          clips="test"):
    """One row per unit and rule. With `clips` test, each row is scored on
    test (`result`) and on test plus val (`result_test_val`). With `clips`
    val, each row is scored on val only (`result`), and has no
    `result_test_val`, because that result would use the test clips."""
    det_value = _det(latents, frame_ids, split, clips) if det else None
    dead = _dead(latents)
    scored = (clips,)
    cand = sp.candidate_latents(latents, split, scored)
    if clips == "test":
        test_val = ("test", "val")
        cand_test_val = sp.candidate_latents(latents, split, test_val)
    out = []
    for unit in units:
        for rule in rules:
            row = {"source": source, "repeat_or_seed": tag, "unit": unit,
                   "rule": rule, "dead": dead, "det": det_value,
                   "result": sp.evaluate(
                       latents, frame_ids, labels, split, unit, rule,
                       scored, cand)}
            if clips == "test":
                row["result_test_val"] = sp.evaluate(
                    latents, frame_ids, labels, split, unit, rule,
                    test_val, cand_test_val)
            out.append(row)
    return out


def _range(rows, source, unit, rule, key):
    """`{"lowest", "mean", "highest"}` of the micro value of `key`, test only."""
    vals = [r["result"]["model"][key]["micro"] for r in rows
            if r["source"] == source and r["unit"] == unit
            and r["rule"] == rule and r["result"]["model"] is not None]
    if not vals:
        return None
    return {"lowest": min(vals), "mean": float(np.mean(vals)), "highest": max(vals)}


def _no_change_range(rows, source, unit, rule):
    """Like `_range`, but the mean bit error of the no-change floor."""
    vals = [r["result"]["no_change"]["bit_error"]["micro"] for r in rows
            if r["source"] == source and r["unit"] == unit
            and r["rule"] == rule and r["result"]["no_change"] is not None]
    if not vals:
        return None
    return {"lowest": min(vals), "mean": float(np.mean(vals)), "highest": max(vals)}


def beats_no_change(bit_error_range, floor_range):
    """True when the mean bit error of `bit_error_range` is lower than the
    mean of its own no-change floor `floor_range`. Either `None` gives `None`:
    missing data is not the same claim as "did not beat the floor"."""
    if bit_error_range is None or floor_range is None:
        return None
    return bit_error_range["mean"] < floor_range["mean"]


def _summary(rows, units, rules):
    """`{source: {unit: {rule: {key: range}}}}` for the learned and random
    sources, and the two ground-truth random sources that have rows."""
    out = {}
    present_gt = tuple(s for s in GT_SOURCES
                       if any(r["source"] == s for r in rows))
    for source in ("learned",) + RANDOM_SOURCES + present_gt:
        out[source] = {}
        for unit in units:
            out[source][unit] = {}
            for rule in rules:
                entry = dict(
                    (key, _range(rows, source, unit, rule, key))
                    for key in ("bit_error", "exact", "hits1"))
                entry["beats_no_change"] = beats_no_change(
                    entry["bit_error"], _no_change_range(rows, source, unit, rule))
                out[source][unit][rule] = entry
    return out


def run(dataset, pairs, oracle=None, units=sp.UNITS, rules=sp.RULES,
        seeds=SEEDS, level="pt", det=False, labels=None, clips="test"):
    """Every row of one dataset. VidVRD has no labels and gives no rows.

    `level` is for HA-ViD only: "pt" is the primitive task, "aa" the atomic
    action. `clips` is "test" (the final table) or "val" (the grid search
    and the choice of a parameter). The effects come from the train clips
    in both cases.
    """
    if clips not in CLIP_CHOICES:
        raise ValueError("clips is %r, not one of %r" % (clips, CLIP_CHOICES))
    first = load_source(pairs[0][0], "learned")
    frame_ids = list(first["frame_ids"])
    if labels is None:
        labels = labels_for(dataset, frame_ids, level=level)
    result = {"dataset": dataset, "pairs": [list(p) for p in pairs],
              "oracle": oracle, "level": level, "clips": clips, "rows": [],
              "summary": {}}
    if labels is None:
        return result
    rows = result["rows"]
    for k, (export, run_dir) in enumerate(pairs):
        src = load_source(export, "learned")
        if list(src["frame_ids"]) != frame_ids:
            raise ValueError("the rows of %s differ from the first export" % export)
        split = row_split(list(src["frame_ids"]), read_split(run_dir))
        rows += _rows("learned", k + 1, src["latents"], list(src["frame_ids"]),
                      labels, split, units, rules, det, clips)
    split = row_split(frame_ids, read_split(pairs[0][1]))
    if oracle:
        o = np.load(oracle)
        if [str(x) for x in o["frame_ids"]] != frame_ids:
            raise ValueError("the oracle rows differ from the first export")
        rows += _rows("oracle", 1, o["latents"], frame_ids, labels, split,
                      units, rules, det, clips)
        for source in GT_SOURCES:
            for seed in seeds:
                s = load_oracle_source(oracle, source, seed)
                rows += _rows(source, seed, s["latents"], frame_ids, labels,
                              split, units, rules, False, clips)
    for source in RANDOM_SOURCES:
        for seed in seeds:
            s = load_source(pairs[0][0], source, seed)
            rows += _rows(source, seed, s["latents"], frame_ids, labels,
                          split, units, rules, False, clips)
    cube_latents, cube_frames, cube_labels, cube_split = sp.hypercube()
    if clips == "val":
        # The control has no val clips. Its held-out part stands for them.
        cube_split = np.where(cube_split == "test", "val", cube_split)
    rows += _rows("hypercube", 0, cube_latents, cube_frames, cube_labels,
                  cube_split, units, rules, False, clips)
    result["summary"] = _summary(rows, units, rules)
    return result


def _num(x, fmt="%.3f"):
    return "-" if x is None else fmt % x


_COLUMNS = ("source", "run", "unit", "rule", "clips", "test (known)",
            "bit error", "bit error macro", "no change", "exact", "no change",
            "Hits@1", "MRR", "Stern P", "Stern R", "applicable", "XOR mean",
            "log2 actions", "labels w/o train", "Det (diagnostic)", "flags")


def _line(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _row_line(r, res, clips):
    """One table line of one row, for one clip set (test or test plus val).

    A row with no known test transition shows dashes for the model numbers.
    """
    c, x = res["counts"], res.get("xor") or {}
    m, nc = res["model"], res["no_change"]
    flags = ",".join(f for f, on in (("dead", r["dead"]),) if on)
    cells = [r["source"], r["repeat_or_seed"], r["unit"], r["rule"], clips]
    if "test_transitions" in c and "test_known" in c:
        cells.append("%d (%d)" % (c["test_transitions"], c["test_known"]))
    else:
        cells.append("-")
    if m is None:
        cells += ["-"] * 9
    else:
        cells += [_num(m["bit_error"]["micro"]), _num(m["bit_error"]["macro"]),
                  _num(nc["bit_error"]["micro"]),
                  _num(m["exact"]["micro"]), _num(nc["exact"]["micro"]),
                  _num(m["hits1"]["micro"]), _num(m["mrr"]["micro"]),
                  _num(m["stern"]["precision"]["micro"]),
                  _num(m["stern"]["recall"]["micro"])]
    applicable = res.get("applicability_recall") or {}
    cells += [_num(applicable.get("micro")),
              _num(x.get("xor_mean"), "%.1f"),
              _num(x.get("log2_actions_after"), "%.1f"),
              c["labels_without_train"], _num(r["det"]), flags]
    return _line(cells)


def _range_str(rng):
    """One cell of the summary table, or a dash when the range is empty."""
    if rng is None:
        return "-"
    return "%.3f / %.3f / %.3f" % (rng["lowest"], rng["mean"], rng["highest"])


def _summary_table(summary, clips="test"):
    """A Markdown table of the lowest, mean and highest micro values of
    bit error, exact share and Hits@1 on the clip set `clips`, for each
    source, unit and rule."""
    cols = ("source", "unit", "rule", "bit error (low / mean / high)",
            "exact (low / mean / high)", "Hits@1 (low / mean / high)")
    lines = ["\n## Summary (%s, micro, over the repeats or seeds)\n" % clips,
             _line(cols), _line(["---"] * len(cols))]
    for source in sorted(summary):
        for unit in sorted(summary[source]):
            for rule in sorted(summary[source][unit]):
                m = summary[source][unit][rule]
                lines.append(_line([source, unit, rule, _range_str(m["bit_error"]),
                                    _range_str(m["exact"]), _range_str(m["hits1"])]))
    return "\n".join(lines) + "\n"


def table(result):
    """One Markdown table of the result, then the summary table.

    A test run gives each row a "test" line and a "test+val" line. A val run
    gives each row a "val" line. The summary comes from the rows, so the JSON
    of an older run, with no `clips` key, also gives a table.
    """
    if not result["rows"]:
        return "%s: no action labels, so -.\n" % result["dataset"]
    clips = result.get("clips", "test")
    head = _line(_COLUMNS) + "\n" + _line(["---"] * len(_COLUMNS)) + "\n"
    lines = []
    for r in result["rows"]:
        lines.append(_row_line(r, r["result"], clips))
        if clips == "test":
            lines.append(_row_line(r, r["result_test_val"], "test+val"))
    units = sorted(set(r["unit"] for r in result["rows"]))
    rules = sorted(set(r["rule"] for r in result["rows"]))
    summary = _summary(result["rows"], units, rules)
    return head + "\n".join(lines) + "\n" + _summary_table(summary, clips)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=("se", "havid", "kit", "vidvrd"))
    ap.add_argument("--pair", nargs=2, action="append", required=True,
                    metavar=("EXPORT", "RUN_DIR"))
    ap.add_argument("--oracle")
    # HA-ViD label level: "pt" primitive task, "aa" atomic action.
    ap.add_argument("--level", default="pt", choices=("pt", "aa"))
    ap.add_argument("--det", action="store_true")
    ap.add_argument("--clips", default="test", choices=CLIP_CHOICES,
                    help="the clips to score: test, or val (for a grid "
                    "search and a choice)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    result = run(a.dataset, [tuple(p) for p in a.pair], oracle=a.oracle,
                 level=a.level, det=a.det, clips=a.clips)
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, "successor_%s%s" % (
        a.dataset, "" if a.clips == "test" else "_" + a.clips))
    with open(stem + ".json", "w") as f:
        json.dump(result, f, indent=1)
    with open(stem + ".md", "w") as f:
        f.write(table(result))
    print("wrote %s.json and %s.md, %d rows" % (stem, stem, len(result["rows"])))


if __name__ == "__main__":
    main()
