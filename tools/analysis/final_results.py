"""Make the main table and the plain figures from the pipeline folder.

Run this script from the public root, at the end of the pipeline:

    .venv-local/bin/python tools/analysis/final_results.py \\
        --pipeline workbench/eval/pipeline/2026-11-01 --out workbench/final-results \\
        [--search out/search-2026-12-07] [--tuned workbench/eval/pipeline/2026-12-07-tuned]

The table uses the test clips and the default setting (blind A*, 10 min,
8 GB, shared tasks, `plans_10m_shared`). The figure of the planning
settings and the figure of the search use the validation clips only. The
search figure reads `best_epoch.json` only, never `test_metrics.json`.
"""

import argparse
import csv
import fnmatch
import glob
import json
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.container import ErrorbarContainer  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

DATASETS = [("se", "SE"), ("havid", "HA-ViD"), ("kit", "KIT"), ("vidvrd", "VidVRD")]
SEARCH_NAME = {"se": "se", "havid": "havid", "kit": "kit3d", "vidvrd": "vidvrd"}
REPS = ["rep1", "rep2", "rep3"]
PLANS = "plans_10m_shared"
MODELS = ["fosae", "fosae_tuned", "random", "gt_values", "gt_objects", "oracle"]
LABEL = {"fosae": "FOSAE", "fosae_tuned": "FOSAE (tuned)", "random": "Random",
         "gt_values": "GT values", "gt_objects": "GT objects", "oracle": "Oracle"}
# (key, column title, higher is better, scale, decimals)
METRICS = [("mAP", "mAP", True, 100.0, 2), ("R@50", "R@50", True, 100.0, 2),
           ("R@100", "R@100", True, 100.0, 2), ("P@1", "P@1", True, 100.0, 2),
           ("pair", "Pair AP", True, 100.0, 2), ("bcubed", "B-cubed F1", True, 100.0, 2),
           ("found", "Found", True, 100.0, 2), ("valid", "Valid", True, 100.0, 2),
           ("step", "Step error (px²)", False, 1.0, 0),
           ("bit_safe", "Bit error (safe)", False, 100.0, 2),
           ("bit_union", "Bit error (union)", False, 100.0, 2)]
OFFICIAL = ("mAP", "R@50", "R@100", "P@1")
DASH = "–"
NOTE = ("All values in % except Step error (px²). Mean ± std over training runs (FOSAE) "
        "or seeds (random sources). Bold: best non-oracle value.")
# One color for each model in every figure. Oracle is a neutral gray: it is
# the upper reference, not a competitor.
COLOR = {"fosae": "#257de0", "random": "#f47230", "gt_values": "#00b894",
         "gt_objects": "#f2a600", "oracle": "#d9d9d9"}
BAR_MODELS = ["fosae", "random", "gt_values", "gt_objects", "oracle"]
INK = "#222222"  # the error bars and the "0" marks
ERR = {"elinewidth": 0.8, "capsize": 2, "capthick": 0.8, "ecolor": INK}
STD_LABEL = "± 1 std"
EDGE = {"edgecolor": "black", "linewidth": 0.6}


def say(text):
    print(text)
    sys.stdout.flush()


# ------------------------------------------------------------ numbers ----
def sample_std(values):
    """The sample standard deviation (ddof 1), or None for fewer than 2 values."""
    values = list(values or [])
    if len(values) < 2:
        return None
    m = sum(values) / len(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (len(values) - 1))


def mean(values):
    return sum(values) / len(values) if values else None


def fmt_cell(values, scale, nd, bold=False):
    """The mean, with "± std" for 2 values or more, or a dash for no value."""
    if not values:
        return DASH
    text = "%.*f" % (nd, mean(values) * scale)
    sd = sample_std(values)
    if sd is not None:
        text += " ± %.*f" % (nd, sd * scale)
    return "**%s**" % text if bold else text


def best_models(cells, higher, scale, nd):
    """The keys of `cells` with the best displayed mean. Empty when fewer
    than 2 displayed values differ."""
    shown = dict((k, round(mean(v) * scale, nd)) for k, v in cells.items() if v)
    if len(set(shown.values())) < 2:
        return set()
    best = max(shown.values()) if higher else min(shown.values())
    return set(k for k, x in shown.items() if x == best)


# ------------------------------------------------------------ readers ----
def load_json(path):
    """The JSON of `path`, or None when the file is absent or broken."""
    try:
        with open(path) as f:
            return json.load(f)
    except (IOError, OSError, ValueError):
        return None


def get(doc, *keys):
    for k in keys:
        if not isinstance(doc, dict):
            return None
        doc = doc.get(k)
    return doc


def test_row(doc, predictor):
    for r in (doc or {}).get("rows", []):
        if r.get("clips") == "test" and r.get("predictor") == predictor:
            return r
    return None


def sources(root, pattern):
    """The subfolders of `root` that match `pattern`, sorted."""
    try:
        names = os.listdir(root)
    except OSError:
        return []
    return sorted(n for n in names if fnmatch.fnmatch(n, pattern)
                  and os.path.isdir(os.path.join(root, n)))


def numbers(values):
    return [float(v) for v in values if v is not None]


def relation_numbers(pipeline, ds):
    """`{model: {metric: values}}` of the relation metrics of one dataset."""
    root = os.path.join(pipeline, ds, "triplet")

    def docs(src):
        return (load_json(os.path.join(root, src, "metrics_%s.json" % ds)),
                load_json(os.path.join(root, src, "ivt_%s.json" % ds)))
    groups = [("fosae", REPS), ("random", sources(root, "random*")),
              ("gt_values", sources(root, "gt_values*")),
              ("gt_objects", sources(root, "gt_objects*"))]
    out = {}
    for model, names in groups:
        cells = dict((k, []) for k in OFFICIAL + ("pair", "bcubed"))
        gt = model.startswith("gt_")
        for src in names:
            m, i = docs(src)
            off = get(m, "fact", "test", "official") if gt else get(test_row(m, "m1_cv"),
                                                                    "official")
            for k in OFFICIAL:
                cells[k].append(get(off, k))
            if gt:
                # the name_free block of a ground-truth source is a copy of rep1
                cells["pair"].append(get(i, "fact", "test", "pooled", "own", "it", "mAP"))
            else:
                cells["pair"].append(get(test_row(i, "fosae_any"), "pooled", "package",
                                         "it", "mAP"))
                cells["bcubed"].append(get(m, "name_free", "bcubed", "f1"))
        out[model] = dict((k, numbers(v)) for k, v in cells.items())
    m1, i1 = docs("rep1")
    oracle = dict((k, numbers([get(test_row(m1, "perfect"), "official", k)])) for k in OFFICIAL)
    oracle["pair"] = numbers([get(test_row(i1, "perfect"), "pooled", "package", "it", "mAP")])
    oracle["bcubed"] = [1.0] if m1 is not None else []  # 100 by definition
    out["oracle"] = oracle
    return out


def plan_group(pipeline, ds, folder, source, clips="test", prefix="weakest_train_blind"):
    """`(records, checked)` of one source over its rule subfolders. None when
    there is no subfolder or a subfolder has no readable file."""
    subs = sorted(glob.glob(os.path.join(pipeline, ds, folder, source, prefix + "*")))
    if not subs:
        return None
    records, checked = [], True
    for sub in subs:
        doc, flag = None, False
        for pattern, flag in (("*_%s_checked.json" % clips, True), ("*_%s.json" % clips, False)):
            files = sorted(glob.glob(os.path.join(sub, pattern)))
            if files:
                doc = load_json(files[0])
                break
        if doc is None:
            return None
        records += doc.get("records", [])
        checked = checked and flag
    return records, checked


def counts_as_found(r):
    """A task whose start equals its goal stays in the total, never found."""
    return bool(r.get("found")) and r.get("reason") != "start_is_goal"


def found_share(records):
    return sum(1 for r in records if counts_as_found(r)) / float(len(records)) \
        if records else None


def valid_share(records, checked):
    if not records or not checked:
        return None
    return sum(1 for r in records if counts_as_found(r) and r.get("valid")) / float(len(records))


def median_step(records):
    """The median S5 box MSE of the checked plans, or None."""
    xs = sorted(r["steps"]["mse"] for r in records
                if r.get("steps") and r["steps"].get("mse") is not None)
    if not xs:
        return None
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2.0


def planning_numbers(pipeline, ds):
    """`{model: {found, valid, step}}`, one value for each repeat or seed."""
    root = os.path.join(pipeline, ds, PLANS)
    groups = [("fosae", REPS), ("random", sources(root, "random*")),
              ("gt_values", sources(root, "gt_values*")),
              ("gt_objects", sources(root, "gt_objects*")), ("oracle", ["oracle"])]
    out = {}
    for model, names in groups:
        found, valid, step = [], [], []
        for src in names:
            g = plan_group(pipeline, ds, PLANS, src)
            if g is None:
                continue
            found.append(found_share(g[0]))
            valid.append(valid_share(*g))
            step.append(median_step(g[0]))
        out[model] = {"found": numbers(found), "valid": numbers(valid), "step": numbers(step)}
    return out


SUCCESSOR_SOURCE = {"fosae": "learned", "random": "random", "gt_values": "gt_values",
                    "gt_objects": "gt_objects", "oracle": "oracle"}


def successor_numbers(pipeline, ds):
    """`{model: {bit_safe, bit_union}}`: the micro bit error of the segment unit."""
    doc = load_json(os.path.join(pipeline, ds, "successor", "successor_%s.json" % ds))
    seen = {}
    for r in (doc or {}).get("rows") or []:
        if r.get("unit") == "segment" and r.get("rule") in ("safe", "union"):
            seen.setdefault((r.get("source"), r["rule"]), []).append(
                (r.get("repeat_or_seed"), get(r, "result", "model", "bit_error", "micro")))
    out = {}
    for model, src in SUCCESSOR_SOURCE.items():
        out[model] = dict(("bit_" + rule, numbers(v for _s, v in sorted(
            seen.get((src, rule), []), key=lambda p: p[0]))) for rule in ("safe", "union"))
    return out


def dataset_block(pipeline, ds, models):
    parts = (relation_numbers(pipeline, ds), planning_numbers(pipeline, ds),
             successor_numbers(pipeline, ds))
    block = {}
    for m in models:
        cells = dict((k, []) for k, _t, _h, _s, _n in METRICS)
        for part in parts:
            cells.update(part.get(m) or {})
        block[m] = cells
    return block


def collect(pipeline, tuned=None):
    """`{ds: {model: {metric: values}}}`. The values are fractions, and pixels
    squared for the step error."""
    data = {}
    for ds, _name in DATASETS:
        data[ds] = dataset_block(pipeline, ds, [m for m in MODELS if m != "fosae_tuned"])
        if tuned and os.path.isfile(os.path.join(tuned, ds, "runs.txt")):
            row = dataset_block(tuned, ds, ["fosae"])["fosae"]
            if any(row.values()):  # a tuned row with no value stays out
                data[ds]["fosae_tuned"] = row
    return data


def val_found(pipeline, ds, folder):
    """FOSAE plans found on the validation clips, one value for each repeat.
    `folder` is the name of the test folder, `plans_10m_shared` and so on."""
    val = "plans_val_" + folder[len("plans_"):]
    prefix = {"plans_10m_shared_lmcut": "weakest_train_lmcut",
              "plans_10m_shared_mands": "weakest_train_mands"}.get(folder, "weakest_train_blind")
    groups = [plan_group(pipeline, ds, val, rep, "val", prefix) for rep in REPS]
    return numbers(found_share(g[0]) for g in groups if g)


def search_values(search):
    """`{ds: {"values": {cfg: best_val_BCE of rung 1}, "winner": cfg or None}}`.
    The winner has the lowest mean `best_val_BCE` of its rung-2 seeds."""
    out = {}
    tail = ("rep1", "video", "vidvrd", "*", "best_epoch.json")
    for ds, _name in DATASETS:
        rung = {}
        for stage, pattern in (("rung1", r"cfg(\d+)$"), ("rung2", r"cfg(\d+)-seed\d+$")):
            rung[stage] = {}
            for path in glob.glob(os.path.join(search, stage, SEARCH_NAME[ds], "*", "cfg*",
                                               *tail)):
                hit = re.match(pattern, path.split(os.sep)[-6])
                value = get(load_json(path), "best_val_BCE")
                if hit and value is not None:
                    rung[stage].setdefault(int(hit.group(1)), []).append(float(value))
        if not rung["rung1"]:
            continue
        means = dict((i, mean(v)) for i, v in rung["rung2"].items())
        out[ds] = {"values": dict((i, v[0]) for i, v in rung["rung1"].items()),
                   "winner": min(means, key=lambda i: (means[i], i)) if means else None}
    return out


# ------------------------------------------------------------ writers ----
def main_table_md(data):
    titles = [t for _k, t, _h, _s, _n in METRICS]
    lines = ["# Main results, test clips, default setting", "", NOTE, "",
             "| Dataset | Model | %s |" % " | ".join(titles),
             "|---|---|%s" % ("---:|" * len(titles))]
    for ds, name in DATASETS:
        block = data.get(ds) or {}
        models = [m for m in MODELS if m in block]
        bold = dict((k, best_models(dict((m, block[m][k]) for m in models if m != "oracle"),
                                    h, s, n)) for k, _t, h, s, n in METRICS)
        for i, m in enumerate(models):
            cells = [fmt_cell(block[m][k], s, n, m in bold[k]) for k, _t, _h, s, n in METRICS]
            lines.append("| %s | %s | %s |" % (name if i == 0 else "", LABEL[m],
                                               " | ".join(cells)))
    return "\n".join(lines) + "\n"


def write_csv(data, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "model", "metric", "n", "mean", "std", "values"])
        for ds, name in DATASETS:
            for m in [m for m in MODELS if m in data.get(ds, {})]:
                for k, title, _h, scale, _n in METRICS:
                    v = [x * scale for x in data[ds][m][k]]
                    sd = sample_std(v)
                    w.writerow([name, LABEL[m], title, len(v), repr(mean(v)) if v else "",
                                "" if sd is None else repr(sd), json.dumps(v)])


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": False, "legend.frameon": False, "pdf.fonttype": 42})


def std_handle():
    """An error bar with no data and no axes. It is the "± 1 std" entry of a
    legend, in the style of the error bars of the bars."""
    cap = Line2D([], [], color=INK, markeredgewidth=ERR["capthick"],
                 markersize=2 * ERR["capsize"])
    bar = LineCollection([], colors=INK, linewidths=ERR["elinewidth"])
    return ErrorbarContainer((None, (cap,), (bar,)), has_xerr=False, has_yerr=True)


def bar_groups(ax, series, colors, scale=100.0):
    """Grouped bars: one group for each dataset, one bar for each series.
    `series[j][i]` is the list of values of series j on dataset i. A dataset
    with no value in any series gets no group. A missing value gets no mark.
    A value of exactly 0 gets a small "0" on the axis. A positive value too
    small to see gets a bar of 1 % of the axis height. The error bar is
    ± 1 sample standard deviation, drawn only when it is not 0."""
    keep = [i for i in range(len(DATASETS)) if any(values[i] for values in series)]
    width = 0.8 / len(series)
    small = []
    for j, values in enumerate(series):
        for x, i in enumerate(keep):
            v = values[i]
            if not v:
                continue
            sd = sample_std(v)
            pos = x - 0.4 + width * (j + 0.5)
            bars = ax.bar(pos, mean(v) * scale, width, color=colors[j],
                          yerr=sd * scale if sd else None, error_kw=ERR, **EDGE)
            if max(v) == 0:
                ax.annotate("0", (pos, 0), xytext=(0, 1), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8, color=INK)
            elif mean(v) > 0:
                small.append(bars.patches[0])
    ax.set_xticks(range(len(keep)))
    ax.set_xticklabels([DATASETS[i][1] for i in keep])
    ax.set_xlim(-0.5, len(keep) - 0.5)
    ax.set_ylim(bottom=0)
    floor = 0.01 * ax.get_ylim()[1]
    for patch in small:
        patch.set_height(max(patch.get_height(), floor))


def tag(ax, text):
    ax.text(-0.14, 1.03, text, transform=ax.transAxes, ha="left", va="bottom")


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight",
                metadata={"CreationDate": None})
    plt.close(fig)
    return [name + ".png", name + ".pdf"]


def fig_main(data, out):
    """Four panels in the column order of the table: relations, planning,
    successor prediction. The axis labels use the column titles of the table."""
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.8))
    title = dict((k, (t, h)) for k, t, h, _s, _n in METRICS)
    for ax, key, letter in zip(axes.flat, ("mAP", "found", "valid", "bit_safe"), "abcd"):
        bar_groups(ax, [[data[ds].get(m, {}).get(key) for ds, _n in DATASETS]
                        for m in BAR_MODELS], [COLOR[m] for m in BAR_MODELS])
        text, higher = title[key]
        ax.set_ylabel("%s (%%)%s" % (text, "" if higher else "\n(lower is better)"))
        tag(ax, "(%s)" % letter)
    handles = [Patch(facecolor=COLOR[m], **EDGE) for m in BAR_MODELS]
    fig.legend(handles + [std_handle()], [LABEL[m] for m in BAR_MODELS] + [STD_LABEL],
               loc="upper center", ncol=len(BAR_MODELS) + 1, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.4, handletextpad=0.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, out, "fig_main")


# (level, test folder name, color). Blue is the default setting, the FOSAE
# setting of the main table.
SENSITIVITY = [[("60 s, 4 GB", "plans_60s_shared", "#bdbdbd"),
                ("10 min, 8 GB", "plans_10m_shared", COLOR["fosae"])],
               [("Per-source tasks", "plans_10m", "#bdbdbd"),
                ("Shared tasks", "plans_10m_shared", COLOR["fosae"])],
               [("Blind A*", "plans_10m_shared", COLOR["fosae"]),
                ("LM-Cut", "plans_10m_shared_lmcut", "#737373"),
                ("Merge-and-Shrink", "plans_10m_shared_mands", "#bdbdbd")]]


def fig_sensitivity(pipeline, out):
    data = [[[val_found(pipeline, ds, folder) for ds, _n in DATASETS]
             for _l, folder, _g in panel] for panel in SENSITIVITY]
    if not any(v for panel in data for level in panel for v in level):
        say("skip: no validation plans under %s, so no sensitivity figure" % pipeline)
        return []
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.9), sharey=True)
    for k, (ax, panel, series, letter) in enumerate(zip(axes, SENSITIVITY, data, "abc")):
        bar_groups(ax, series, [g for _l, _f, g in panel])
        ax.set_ylim(0, 100)
        handles = [Patch(facecolor=g, **EDGE) for _l, _f, g in panel]
        labels = [l for l, _f, _g in panel]
        if k == 0:
            handles.append(std_handle())
            labels.append(STD_LABEL)
        ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=1,
                  borderaxespad=0, handlelength=1.2, handletextpad=0.5)
        ax.text(0.02, 0.98, "(%s)" % letter, transform=ax.transAxes, ha="left", va="top")
    axes[0].set_ylabel("Found (%)\nFOSAE, validation clips")
    fig.tight_layout()
    return save(fig, out, "fig_planning_sensitivity_val")


def fig_search(values, out):
    """One row for each dataset, one dot for each configuration at its
    stage-1 (rung-1) `best_val_BCE`. The winner has the lowest mean of its
    stage-2 seeds, so it is not always the leftmost dot. False when there
    is no value."""
    names = [(ds, n) for ds, n in DATASETS if ds in values]
    if not names:
        return False
    # (label, color, dot area) in the order of drawing: the winner is on top
    kinds = [("Other configurations", "#d9d9d9", 22), ("Anchor (cfg0)", "#595959", 30),
             ("Winner (stage 2)", COLOR["fosae"], 44)]
    fig, ax = plt.subplots(figsize=(6.5, 0.4 * len(names) + 1.0))
    for row, (ds, name) in enumerate(names):
        vals, winner = values[ds]["values"], values[ds]["winner"]
        ax.axhline(row, color="#eeeeee", linewidth=0.8, zorder=0)
        groups = [[i for i in vals if i not in (0, winner)], [0], [winner]]
        for (_l, color, area), keys in zip(kinds, groups):
            xs = [vals[i] for i in keys if i in vals]
            ax.scatter(xs, [row] * len(xs), s=area, color=color, edgecolors="black",
                       linewidths=0.6, zorder=2)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n for _d, n in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Best validation BCE, stage 1 (lower is better)")
    fig.legend([Line2D([], [], linestyle="none", marker="o", markersize=math.sqrt(a),
                       markerfacecolor=c, markeredgecolor="black", markeredgewidth=0.6)
                for _l, c, a in reversed(kinds)], [l for l, _c, _a in reversed(kinds)],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, "fig_search_val")
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pipeline", required=True, help="the pipeline folder of the test run")
    p.add_argument("--out", required=True, help="the output folder")
    p.add_argument("--search", help="the folder of the search runs (rung 1 and rung 2)")
    p.add_argument("--tuned", help="the pipeline folder of the tuned FOSAE runs")
    args = p.parse_args(argv)
    style()
    os.makedirs(args.out, exist_ok=True)
    tuned = args.tuned if args.tuned and os.path.isdir(args.tuned) else None
    if args.tuned and tuned is None:
        say("skip: no tuned folder %s, so no tuned row" % args.tuned)
    data = collect(args.pipeline, tuned)
    if tuned and not any("fosae_tuned" in b for b in data.values()):
        say("skip: no <dataset>/runs.txt under %s, so no tuned row" % tuned)
    with open(os.path.join(args.out, "main_table.md"), "w") as f:
        f.write(main_table_md(data))
    write_csv(data, os.path.join(args.out, "main_table.csv"))
    files = ["main_table.md", "main_table.csv"] + fig_main(data, args.out)
    files += fig_sensitivity(args.pipeline, args.out)
    if args.search:
        values = search_values(args.search) if os.path.isdir(args.search) else {}
        if fig_search(values, args.out):
            files += ["fig_search_val.png", "fig_search_val.pdf"]
        else:
            say("skip: no rung-1 best_epoch.json under %s, so no search figure" % args.search)
    command = ".venv-local/bin/python tools/analysis/final_results.py --pipeline %s --out %s" % (
        args.pipeline, args.out)
    for flag in ("search", "tuned"):
        if getattr(args, flag):
            command += " --%s %s" % (flag, getattr(args, flag))
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("# Final results\n\n    %s\n\n%s\n" % (
            command, "\n".join("- `%s`" % n for n in files)))
    for name in files:
        say("wrote %s" % os.path.join(args.out, name))


if __name__ == "__main__":
    main()
