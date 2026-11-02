#!/usr/bin/env python3
"""Successor prediction on the sources of one dataset, as JSON and a table.

Spec sections 5 and 5.1 of
`workbench/notes/plans/2026-10-30-evaluation-design.md`. Each learned export
comes with the run folder that holds its split. The random source (the main
worst case), R1 and R2 come from the first export, over the seeds. The oracle export holds the rows of the first
export. A hypercube control and the no-change prediction come with every
run::

    .venv-local/bin/python metrics/successor_run.py --dataset se \\
        --pair EXPORT.npz RUN_DIR [--pair EXPORT.npz RUN_DIR ...] \\
        [--oracle ORACLE.npz] [--det] --out workbench/eval/successor/<date>/

numpy and the standard library, Python 3.6.
"""

import argparse
import json
import os

import numpy as np

from metrics import successor as sp
from metrics.action_labels import labels_for
from metrics.liveness import distinct_latents
from metrics.sources import SEEDS, clip_of, frame_of, load_source, \
    read_split, row_split

RANDOM_SOURCES = ("random", "R1", "R2")


def _dead(latents):
    """True when the rows hold one distinct latent or none.

    "Dead" here means one distinct latent, as `metrics/liveness.py` counts
    it. `tools/analysis/export_liveness.py` uses another rule: no bit on.
    """
    return distinct_latents(latents) <= 1


def _segments(frame_ids):
    """The clip key of each row for Det: `<clip>#<segment>`.

    The segment number starts at 0 in each clip. It grows by 1 at each
    frame gap, where the frame numbers of two rows differ by a value other
    than 1 (spec 2.3). So no transition steps over a gap.
    """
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
    """Det of `metrics/m6_determinism.py` on the test rows, a diagnostic.

    Each clip splits at its frame gaps first, so Det sees the transitions
    of spec 2.3 only.
    """
    from metrics.m6_determinism import analyse
    rows = np.where(split == "test")[0]
    clips = _segments([frame_ids[i] for i in rows])
    return analyse(np.asarray(latents)[rows], clips).get("determinism")


def _rows(source, tag, latents, frame_ids, labels, split, units, rules, det):
    det_value = _det(latents, frame_ids, split) if det else None
    dead = _dead(latents)
    out = []
    for unit in units:
        for rule in rules:
            out.append({"source": source, "repeat_or_seed": tag, "unit": unit,
                        "rule": rule, "dead": dead, "det": det_value,
                        "result": sp.evaluate(latents, frame_ids, labels,
                                              split, unit, rule),
                        "result_test_val": sp.evaluate(
                            latents, frame_ids, labels, split, unit, rule,
                            test_splits=("test", "val"))})
    return out


def _range(rows, source, unit, rule, key):
    """`{"lowest", "mean", "highest"}` of the micro value of `key`, test only."""
    vals = [r["result"]["model"][key]["micro"] for r in rows
            if r["source"] == source and r["unit"] == unit
            and r["rule"] == rule and r["result"]["model"] is not None]
    if not vals:
        return None
    return {"lowest": min(vals), "mean": float(np.mean(vals)), "highest": max(vals)}


def _summary(rows, units, rules):
    """`{source: {unit: {rule: {key: range}}}}` for learned and the random sources."""
    out = {}
    for source in ("learned",) + RANDOM_SOURCES:
        out[source] = {}
        for unit in units:
            out[source][unit] = {}
            for rule in rules:
                out[source][unit][rule] = dict(
                    (key, _range(rows, source, unit, rule, key))
                    for key in ("bit_error", "exact", "hits1"))
    return out


def run(dataset, pairs, oracle=None, units=sp.UNITS, rules=sp.RULES,
        seeds=SEEDS, level="pt", det=False, labels=None):
    """Every row of one dataset. VidVRD has no labels and gives no rows."""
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
    for source in RANDOM_SOURCES:
        for seed in seeds:
            s = load_source(pairs[0][0], source, seed)
            rows += _rows(source, seed, s["latents"], frame_ids, labels,
                          split, units, rules, False)
    hz, hf, hl, hs = sp.hypercube()
    rows += _rows("hypercube", 0, hz, hf, hl, hs, units, rules, False)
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

    A row with no known test transition has no model numbers. It still
    shows its transition counts, its applicability and its XOR numbers.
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
    """A small Markdown table: lowest, mean and highest of the test micro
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
    """One Markdown table of the result, then the summary of section 5.1.

    Each row of `result["rows"]` gives two lines: `clips` holds "test" for
    `result` and "test+val" for `result_test_val`. The summary comes from
    `result["rows"]`, never from `result["summary"]`, so that `table` also
    reads the JSON of an older run whose summary has another shape.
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
