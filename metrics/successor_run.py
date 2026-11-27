#!/usr/bin/env python3
"""Successor prediction on the sources of one dataset, as JSON and a table.

Each learned export comes with the run folder that holds its split. The
random sources come from the first export, one per seed. An oracle export
holds the rows of the first export. Every run adds a hypercube control and
the no-change prediction. The method is in `successor.py`::

    .venv-local/bin/python metrics/successor_run.py --dataset se \\
        --pair EXPORT.npz RUN_DIR [--pair EXPORT.npz RUN_DIR ...] \\
        [--oracle ORACLE.npz] [--det] --out workbench/eval/successor/<date>/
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


def _det(latents, frame_ids, split):
    """The determinism (Det) of `m6_determinism.py` on the test rows, split
    at the frame gaps. A diagnostic only."""
    from metrics.m6_determinism import analyse
    rows = np.where(split == "test")[0]
    clips = _segments([frame_ids[i] for i in rows])
    return analyse(np.asarray(latents)[rows], clips).get("determinism")


def _rows(source, tag, latents, frame_ids, labels, split, units, rules, det):
    """One row per unit and rule, scored on test and on test plus val."""
    det_value = _det(latents, frame_ids, split) if det else None
    dead = _dead(latents)
    test_only, test_val = ("test",), ("test", "val")
    cand_test = sp.candidate_latents(latents, split, test_only)
    cand_test_val = sp.candidate_latents(latents, split, test_val)
    out = []
    for unit in units:
        for rule in rules:
            out.append({"source": source, "repeat_or_seed": tag, "unit": unit,
                        "rule": rule, "dead": dead, "det": det_value,
                        "result": sp.evaluate(
                            latents, frame_ids, labels, split, unit, rule,
                            test_only, cand_test),
                        "result_test_val": sp.evaluate(
                            latents, frame_ids, labels, split, unit, rule,
                            test_val, cand_test_val)})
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
        seeds=SEEDS, level="pt", det=False, labels=None):
    """Every row of one dataset. VidVRD has no labels and gives no rows.

    `level` is for HA-ViD only: "pt" is the primitive task, "aa" the atomic
    action.
    """
    first = load_source(pairs[0][0], "learned")
    frame_ids = list(first["frame_ids"])
    if labels is None:
        labels = labels_for(dataset, frame_ids, level=level)
    result = {"dataset": dataset, "pairs": [list(p) for p in pairs],
              "oracle": oracle, "level": level, "rows": [], "summary": {}}
    if labels is None:
        return result
    rows = result["rows"]
    for k, (export, run_dir) in enumerate(pairs):
        src = load_source(export, "learned")
        if list(src["frame_ids"]) != frame_ids:
            raise ValueError("the rows of %s differ from the first export" % export)
        split = row_split(list(src["frame_ids"]), read_split(run_dir))
        rows += _rows("learned", k + 1, src["latents"], list(src["frame_ids"]),
                      labels, split, units, rules, det)
    split = row_split(frame_ids, read_split(pairs[0][1]))
    if oracle:
        o = np.load(oracle)
        if [str(x) for x in o["frame_ids"]] != frame_ids:
            raise ValueError("the oracle rows differ from the first export")
        rows += _rows("oracle", 1, o["latents"], frame_ids, labels, split,
                      units, rules, det)
        for source in GT_SOURCES:
            for seed in seeds:
                s = load_oracle_source(oracle, source, seed)
                rows += _rows(source, seed, s["latents"], frame_ids, labels,
                              split, units, rules, False)
    for source in RANDOM_SOURCES:
        for seed in seeds:
            s = load_source(pairs[0][0], source, seed)
            rows += _rows(source, seed, s["latents"], frame_ids, labels,
                          split, units, rules, False)
    cube_latents, cube_frames, cube_labels, cube_split = sp.hypercube()
    rows += _rows("hypercube", 0, cube_latents, cube_frames, cube_labels,
                  cube_split, units, rules, False)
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


def _summary_table(summary):
    """A Markdown table of the lowest, mean and highest test micro values of
    bit error, exact share and Hits@1, for each source, unit and rule."""
    cols = ("source", "unit", "rule", "bit error (low / mean / high)",
            "exact (low / mean / high)", "Hits@1 (low / mean / high)")
    lines = ["\n## Summary (test, micro, over the repeats or seeds)\n",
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

    Each row gives a "test" line and a "test+val" line. The summary comes
    from the rows, so the JSON of an older run also gives a table.
    """
    if not result["rows"]:
        return "%s: no action labels, so -.\n" % result["dataset"]
    head = _line(_COLUMNS) + "\n" + _line(["---"] * len(_COLUMNS)) + "\n"
    lines = []
    for r in result["rows"]:
        lines.append(_row_line(r, r["result"], "test"))
        lines.append(_row_line(r, r["result_test_val"], "test+val"))
    units = sorted(set(r["unit"] for r in result["rows"]))
    rules = sorted(set(r["rule"] for r in result["rows"]))
    summary = _summary(result["rows"], units, rules)
    return head + "\n".join(lines) + "\n" + _summary_table(summary)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=("se", "havid", "kit", "vidvrd"))
    ap.add_argument("--pair", nargs=2, action="append", required=True,
                    metavar=("EXPORT", "RUN_DIR"))
    ap.add_argument("--oracle")
    # HA-ViD label level: "pt" primitive task, "aa" atomic action.
    ap.add_argument("--level", default="pt", choices=("pt", "aa"))
    ap.add_argument("--det", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    result = run(a.dataset, [tuple(p) for p in a.pair], oracle=a.oracle,
                 level=a.level, det=a.det)
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, "successor_%s" % a.dataset)
    with open(stem + ".json", "w") as f:
        json.dump(result, f, indent=1)
    with open(stem + ".md", "w") as f:
        f.write(table(result))
    print("wrote %s.json and %s.md, %d rows" % (stem, stem, len(result["rows"])))


if __name__ == "__main__":
    main()
