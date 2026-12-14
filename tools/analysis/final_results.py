"""Make the main table and the plain figures from the pipeline folder.

Run this script from the public root, at the end of the pipeline:

    .venv-local/bin/python tools/analysis/final_results.py \\
        --pipeline workbench/eval/pipeline/2026-11-01 --out workbench/final-results \\
        --model workbench/eval/pipeline/2026-12-07-tuned [--search out/search-2026-12-07]

FOSAE is the configuration with the best validation loss of the search of
each dataset, trained on that dataset only: the runs of `--model`. The
random baseline Random keeps the FOSAE bindings, so it also comes from
`--model`. GT values, GT objects and the Oracle use the ground-truth export
only, and they come from `--pipeline`. The table uses the test clips and the
default setting (blind A*, 10 min, 8 GB, shared tasks, `plans_10m_shared`). The figure of the planning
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
from matplotlib.legend_handler import HandlerBase  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

DATASETS = [("se", "SE"), ("havid", "HA-ViD"), ("kit", "KIT"), ("vidvrd", "VidVRD")]
SEARCH_NAME = {"se": "se", "havid": "havid", "kit": "kit3d", "vidvrd": "vidvrd"}
REPS = ["rep1", "rep2", "rep3"]
PLANS = "plans_10m_shared"
MODELS = ["fosae", "random", "gt_values", "gt_objects", "oracle"]
# The rows that depend on the FOSAE model: FOSAE, and Random, which keeps the
# FOSAE bindings. The other rows use the ground-truth export only.
MODEL_ROWS = ["fosae", "random"]
LABEL = {"fosae": "FOSAE", "random": "Random",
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
# The column groups of the table: relations, planning, successor prediction.
GROUPS = [("Relations", 6), ("Planning", 3), ("Successor", 2)]
DASH = "–"
KEY = ("Values in % (Step error in px²). Mean ± std over the training runs (FOSAE) or the "
       "seeds (random sources). Bold: best value without the Oracle.\n↓: lower is better. "
       "–: no value. Test clips, default setting (blind A*, 10 min, 8 GB, shared tasks).")
BEST_KEY = ("FOSAE rows: the one run with the lowest validation loss (no ±). Other rows: mean "
            "± std over the seeds. Values in % (Step error in px²).\nBold: best value without "
            "the Oracle. ↓: lower is better. –: no value. Test clips, default setting (blind A*, "
            "10 min, 8 GB, shared tasks).")
# One color for each model in every figure. Oracle is a neutral gray: it is
# the upper reference, not a competitor.
COLOR = {"fosae": "#257de0", "random": "#f47230", "gt_values": "#00b894",
         "gt_objects": "#f2a600", "oracle": "#d9d9d9"}
BAR_MODELS = ["fosae", "random", "gt_values", "gt_objects", "oracle"]
INK = "#222222"  # the "0" marks
ALPHA = 0.35  # the light top of a bar: from the mean to the mean plus 1 std
STD_LABEL = "Light top: mean + 1 std"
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


def relation_numbers(pipeline, ds, reps=REPS):
    """`{model: {metric: values}}` of the relation metrics of one dataset.
    `reps` are the FOSAE runs to read."""
    root = os.path.join(pipeline, ds, "triplet")

    def docs(src):
        return (load_json(os.path.join(root, src, "metrics_%s.json" % ds)),
                load_json(os.path.join(root, src, "ivt_%s.json" % ds)))
    groups = [("fosae", reps), ("random", sources(root, "random*")),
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


def planning_numbers(pipeline, ds, reps=REPS):
    """`{model: {found, valid, step}}`, one value for each repeat or seed."""
    root = os.path.join(pipeline, ds, PLANS)
    groups = [("fosae", reps), ("random", sources(root, "random*")),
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


def successor_numbers(pipeline, ds, reps=REPS):
    """`{model: {bit_safe, bit_union}}`: the micro bit error of the segment unit.
    The FOSAE rows ("learned") have the repeat numbers 1 to 3 of `reps`."""
    doc = load_json(os.path.join(pipeline, ds, "successor", "successor_%s.json" % ds))
    keep = set(int(r[len("rep"):]) for r in reps)
    seen = {}
    for r in (doc or {}).get("rows") or []:
        if r.get("source") == "learned" and r.get("repeat_or_seed") not in keep:
            continue
        if r.get("unit") == "segment" and r.get("rule") in ("safe", "union"):
            seen.setdefault((r.get("source"), r["rule"]), []).append(
                (r.get("repeat_or_seed"), get(r, "result", "model", "bit_error", "micro")))
    out = {}
    for model, src in SUCCESSOR_SOURCE.items():
        out[model] = dict(("bit_" + rule, numbers(v for _s, v in sorted(
            seen.get((src, rule), []), key=lambda p: p[0]))) for rule in ("safe", "union"))
    return out


def dataset_block(pipeline, ds, models, reps=REPS):
    parts = (relation_numbers(pipeline, ds, reps), planning_numbers(pipeline, ds, reps),
             successor_numbers(pipeline, ds, reps))
    block = {}
    for m in models:
        cells = dict((k, []) for k, _t, _h, _s, _n in METRICS)
        for part in parts:
            cells.update(part.get(m) or {})
        block[m] = cells
    return block


def model_folder(pipeline, model, ds):
    """The folder of the FOSAE runs of `ds`: `model` when it has
    `<ds>/runs.txt`, `pipeline` otherwise."""
    if model and os.path.isfile(os.path.join(model, ds, "runs.txt")):
        return model
    return pipeline


def collect(pipeline, model=None):
    """`{ds: {row: {metric: values}}}`. FOSAE and Random come from
    `model_folder`, GT values, GT objects and the Oracle from `pipeline`. The
    values are fractions, and pixels squared for the step error."""
    data = {}
    for ds, _name in DATASETS:
        data[ds] = dataset_block(pipeline, ds, MODELS)
        folder = model_folder(pipeline, model, ds)
        if folder != pipeline:
            data[ds].update(dataset_block(folder, ds, MODEL_ROWS))
    return data


def best_rep(pipeline, ds):
    """`(rep, best_val_BCE)` of the run of `<ds>/runs.txt` with the lowest
    validation loss, or None. It reads `best_epoch.json` only, so the choice
    uses the validation clips and never the test clips."""
    try:
        with open(os.path.join(pipeline, ds, "runs.txt")) as f:
            runs = [line.strip() for line in f if line.strip()]
    except (IOError, OSError):
        return None
    found = []
    for rep, run in zip(REPS, runs):
        value = get(load_json(os.path.join(run, "best_epoch.json")), "best_val_BCE")
        if value is not None:
            found.append((float(value), rep))
    return (min(found)[1], min(found)[0]) if found else None


def collect_best(pipeline, model=None):
    """`(data, chosen)`: the data of `collect`, with the FOSAE row of each
    dataset replaced by its run with the lowest validation loss. `chosen` is
    `{ds: (rep, best_val_BCE)}`."""
    data, chosen = collect(pipeline, model), {}
    for ds, _name in DATASETS:
        folder = model_folder(pipeline, model, ds)
        pick = best_rep(folder, ds)
        if pick is None:
            data[ds].pop("fosae", None)
            continue
        data[ds]["fosae"] = dataset_block(folder, ds, ["fosae"], [pick[0]])["fosae"]
        chosen[ds] = pick
    return data, chosen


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
def bold_cells(block, models):
    """`{metric: set of models}`: the best non-oracle means of one dataset."""
    return dict((k, best_models(dict((m, block[m][k]) for m in models if m != "oracle"),
                                h, s, n)) for k, _t, h, s, n in METRICS)


def table_lines(data):
    titles = [t for _k, t, _h, _s, _n in METRICS]
    lines = ["| Dataset | Model | %s |" % " | ".join(titles),
             "|---|---|%s" % ("---:|" * len(titles))]
    for ds, name in DATASETS:
        block = data.get(ds) or {}
        models = [m for m in MODELS if m in block]
        bold = bold_cells(block, models)
        for i, m in enumerate(models):
            cells = [fmt_cell(block[m][k], s, n, m in bold[k]) for k, _t, _h, s, n in METRICS]
            lines.append("| %s | %s | %s |" % (name if i == 0 else "", LABEL[m],
                                               " | ".join(cells)))
    return lines


def count_text(nums):
    """"3", "2 to 3" or a dash: the numbers of values of the cells."""
    nums = sorted(set(n for n in nums if n))
    if not nums:
        return DASH
    return str(nums[0]) if len(nums) == 1 else "%d to %d" % (nums[0], nums[-1])


def counts_lines(data):
    """The number of values behind each mean, and the cells with fewer
    values than the same model and metric on the other datasets."""
    keys = [k for k, _t, _h, _s, _n in METRICS]
    models = [m for m in MODELS if any(m in data.get(ds, {}) for ds, _n in DATASETS)]

    def n_of(ds, m, k):
        return len(data.get(ds, {}).get(m, {}).get(k) or [])
    lines = ["| Model | %s |" % " | ".join(t for _k, t, _h, _s, _n in METRICS),
             "|---|%s" % ("---:|" * len(keys))]
    fewer = []
    for m in models:
        cells = []
        for k, title, _h, _s, _n in METRICS:
            nums = [n_of(ds, m, k) for ds, _name in DATASETS]
            cells.append(count_text(nums))
            top = max(nums)
            fewer += ["%s, %s, %s: %d of %d" % (name, LABEL[m], title, n_of(ds, m, k), top)
                      for ds, name in DATASETS if 0 < n_of(ds, m, k) < top]
        lines.append("| %s | %s |" % (LABEL[m], " | ".join(cells)))
    return lines, fewer


EXPLAIN = """\
## How to read the table

Each row is a model or a reference source. Each column is one metric of the
evaluation framework. FOSAE and Random use the FOSAE runs of `{model}`.
GT values, GT objects and the Oracle use `{pipeline}`. All values come from the test clips. The planning
setting is the default: blind A*, 10 minutes and 8 GB for each task. All the
sources plan the same tasks. `table_main.png` is the same table for slides,
with a key only.

### Why a ± after a value

FOSAE has 3 training runs of one configuration (rep1 to rep3). Training has
random parts, so the runs can give different values.

Each random source has several seeds, and each seed can give a different
value. The table shows the mean, and after the ± the sample standard deviation
(n - 1 in the denominator). The ± shows how much a value changes from one run
or seed to the next. The Oracle has no random part, so it has one value and
no ±.

In the figures, the light top of a bar goes up to the mean plus 1 standard
deviation. A bar with 1 value or a standard deviation of 0 has no light top.

Number of values behind each mean (n), over the 4 datasets:

{counts}

{fewer}

### Why percentages

All the metrics except the Step error have values from 0 to 1. mAP, R@50,
R@100, P@1, Pair AP and B-cubed F1 measure the relation predictions. Found and
Valid are the shares of the planning tasks with a plan and with a valid plan.
The bit errors are the shares of wrong bits in the predicted next state.

The table multiplies these values by 100. This does not change the result:
0.2345 and 23.45 % are the same value. Relation detection papers on VidVRD
show mAP and R@K in %, for example RePro (`notes/lit/papers/gao2023repro.txt`,
Table 2). The table uses % for all these metrics, so that their columns have
the same scale.

The Step error is a squared error of box positions, not a share. For one step,
it is the sum of the squared errors of the 4 box coordinates, as a mean over
the objects and frames. The unit is px² on the 300 x 200 canvas of the plan
check (`planner/plan_check.py`). Each run gives the median over its checked
plans, and the table shows the mean of these medians. The median includes the
tasks with the same start and goal, as the plan check does.

### Why the mean and not the best run

To pick the best of the 3 runs by its test values is a choice with the test
clips. The supervisors ask that the choice of the best parameters uses only
the train and validation clips (`notes/thesis/SUPERVISOR.md`, section 6). The
operative reading of that section applies the rule to every choice, so also
to the choice of a run. The best test value of 3 runs is also higher than the
value of a new run on average.

Papers on learned symbols show the mean and the standard deviation over
several runs or seeds (`notes/lit/rw-notes/ahmetoglu2022deepsym.md`,
`silver2023predicate.md`). RePro and VrdONE show one value for each method.
`best_run_table.md` shows the choice that the rule permits. For each dataset,
it keeps the FOSAE run with the lowest validation loss (best validation
BCE). This choice does not use the test clips.

### Bold, Oracle and dashes

- Bold: the best mean of each column in each dataset, without the Oracle.
  Higher is better, except for the Step error and the bit errors. Equal means
  at the shown precision are all bold. A column with fewer than 2 different
  means has no bold.
- Oracle: it uses the ground-truth relations as bits in place of the learned
  states. It is a reference, not a competitor, so it gets no bold. It does not
  always have the best value. A task with the same start and goal never counts
  as found, so another source can have a higher Found (HA-ViD). The B-cubed F1
  of the Oracle is 100 by definition, not a measurement.
- A dash means that the cell has no value:
  - Valid and Step error: the plan check needs the box decoder of a FOSAE run.
    GT values, GT objects and the Oracle use the ground-truth relations, which
    have no decoder. The Step error also needs at least one found plan, and
    Random finds none.
  - B-cubed F1: GT values and GT objects have no name-free result of their
    own. Their file holds a copy of the rep1 result, so the table does not use
    it.
  - Bit errors on VidVRD: the successor test needs action labels, and VidVRD
    has none.
"""


def main_table_md(data, model="--model", pipeline="--pipeline"):
    counts, fewer = counts_lines(data)
    fewer_text = ("Cells with fewer values (one run has no value for the metric):\n\n" +
                  "\n".join("- %s" % f for f in fewer)) if fewer else \
        "Every cell has the full number of values of its model and metric."
    return "\n".join(["# Main results, test clips, default setting", ""] + table_lines(data) +
                     ["", EXPLAIN.format(counts="\n".join(counts), fewer=fewer_text,
                                         model=model, pipeline=pipeline)])


def best_run_md(data, chosen):
    picks = ["%s: %s (best validation BCE %.5f)" % ((name,) + chosen[ds])
             for ds, name in DATASETS if ds in chosen]
    return "\n".join(
        ["# Best run by validation loss, test clips, default setting", "",
         "Each FOSAE row is the one run with the lowest best validation BCE, so it has no ±. "
         "The other rows are the same as in `main_table.md`.", ""] + table_lines(data) +
        ["", "Chosen runs:", ""] + ["- %s" % p for p in picks]) + "\n"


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


class StdKey(object):
    """The legend entry of the light top of the bars."""


class StdKeyHandler(HandlerBase):
    """Draws a `StdKey`: a gray bar with a light top, as the bars have."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height,
                       fontsize, trans):
        x, y, cut = -xdescent, -ydescent, 0.55 * height
        return [Rectangle((x, y), width, cut, facecolor="#7f7f7f", transform=trans, **EDGE),
                Rectangle((x, y + cut), width, height - cut, facecolor="#7f7f7f", alpha=ALPHA,
                          linewidth=0, transform=trans)]


def legend_with_std(owner, handles, labels, **kwargs):
    """A legend of `handles` and `labels`, with the light top entry last."""
    return owner.legend(handles + [StdKey()], labels + [STD_LABEL],
                        handler_map={StdKey: StdKeyHandler()}, handleheight=1.3, **kwargs)


def bar_groups(ax, series, colors, scale=100.0):
    """Grouped bars: one group for each dataset, one bar for each series.
    `series[j][i]` is the list of values of series j on dataset i. A dataset
    with no value in any series gets no group. A missing value gets no mark.
    A value of exactly 0 gets a small "0" on the axis. A positive value too
    small to see gets a bar of 1 % of the axis height. The solid bar is the
    mean. A light top of the same color goes up to the mean plus 1 sample
    standard deviation. A bar with 1 value or a std of 0 has no light top."""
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
            if sd:
                ax.bar(pos, (mean(v) + sd) * scale, width, color=colors[j], alpha=ALPHA,
                       linewidth=0, zorder=1)
            bars = ax.bar(pos, mean(v) * scale, width, color=colors[j], zorder=2, **EDGE)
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
        text = text.replace(" (safe)", ", safe")
        ax.set_ylabel("%s (%%)%s" % (text, "" if higher else "\nlower is better"))
        tag(ax, "(%s)" % letter)
    legend_with_std(fig, [Patch(facecolor=COLOR[m], **EDGE) for m in BAR_MODELS],
                    [LABEL[m] for m in BAR_MODELS], loc="upper center",
                    ncol=len(BAR_MODELS) + 1, bbox_to_anchor=(0.5, 1.0), handlelength=1.4,
                    handletextpad=0.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, out, "fig_main")


# (level, test folder name, color). Blue is the default setting, the FOSAE
# setting of the main table.
SENSITIVITY = [[("60 s, 4 GB", "plans_60s_shared", "#a0a0a0"),
                ("10 min, 8 GB (default)", "plans_10m_shared", COLOR["fosae"])],
               [("Per-source tasks", "plans_10m", "#a0a0a0"),
                ("Shared tasks (default)", "plans_10m_shared", COLOR["fosae"])],
               [("Blind A* (default)", "plans_10m_shared", COLOR["fosae"]),
                ("LM-Cut", "plans_10m_shared_lmcut", "#737373"),
                ("Merge-and-Shrink", "plans_10m_shared_mands", "#c8c8c8")]]


def fig_sensitivity(pipeline, out, model=None):
    data = [[[val_found(model_folder(pipeline, model, ds), ds, folder) for ds, _n in DATASETS]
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
        place = dict(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=1, borderaxespad=0,
                     handlelength=1.2, handletextpad=0.5)
        if k == 0:
            legend_with_std(ax, handles, labels, **place)
        else:
            ax.legend(handles, labels, **place)
        ax.text(0.02, 0.98, "(%s)" % letter, transform=ax.transAxes, ha="left", va="top")
    axes[0].set_ylabel("Found (%)\nFOSAE, validation clips")
    fig.tight_layout()
    return save(fig, out, "fig_planning_sensitivity_val")


def fig_search(values, out):
    """One panel for each dataset: the stage-1 (rung-1) `best_val_BCE` of each
    configuration, best at the top. The winner has the lowest mean of its
    stage-2 seeds, so it is not always the top bar. False when there is no
    value."""
    names = [(ds, n) for ds, n in DATASETS if ds in values]
    if not names:
        return False
    kinds = [(COLOR["fosae"], "Winner (chosen in stage 2)"), ("#595959", "cfg0 (anchor)"),
             ("#d9d9d9", "Other configurations")]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 9.0))
    for ax, (ds, name), letter in zip(axes.flat, names, "abcd"):
        vals, winner = values[ds]["values"], values[ds]["winner"]
        order = sorted(vals, key=lambda i: (vals[i], i))
        colors = [kinds[0][0] if i == winner else kinds[1][0] if i == 0 else kinds[2][0]
                  for i in order]
        ax.barh(range(len(order)), [vals[i] for i in order], color=colors, **EDGE)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(["cfg%d" % i for i in order])
        ax.invert_yaxis()
        ax.set_xlabel("Best validation BCE, stage 1\n(lower is better)")
        ax.text(0.0, 1.02, "(%s) %s" % (letter, name), transform=ax.transAxes, ha="left",
                va="bottom")
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.legend([Patch(facecolor=c, **EDGE) for c, _l in kinds], [l for _c, l in kinds],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out, "fig_search_val")
    return True


# The column titles of the slide table: short, on two lines.
SLIDE_TITLE = {"pair": "Pair\nAP", "bcubed": "B-cubed\nF1", "step": "Step error\n(px²) ↓",
               "bit_safe": "Bit error\nsafe ↓", "bit_union": "Bit error\nunion ↓"}


def fig_table(data, out, name="table_main", key=None):
    """The main table as an image for slides: the same cells as
    `main_table.md`, with the key under the table and no other text."""
    rows = [(ds, dname, m) for ds, dname in DATASETS for m in MODELS if m in data.get(ds, {})]
    if not rows:
        return []
    first_w, model_w, col_w, row_h, head_h = 0.95, 1.35, 1.2, 0.3, 0.95
    width = first_w + model_w + col_w * len(METRICS)
    height = head_h + row_h * len(rows) + 0.75
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    x0 = first_w + model_w
    # the group titles, each over its columns, with a short rule under it
    col = 0
    for title, span in GROUPS:
        left, right = x0 + col * col_w + 0.08, x0 + (col + span) * col_w - 0.08
        ax.text((left + right) / 2, 0.2, title, ha="center", va="center", fontsize=11)
        ax.plot([left, right], [0.36, 0.36], color=INK, linewidth=0.6)
        col += span
    ax.text(0.08, 0.68, "Dataset", ha="left", va="center", fontsize=11, weight="bold")
    ax.text(first_w, 0.68, "Model", ha="left", va="center", fontsize=11, weight="bold")
    for j, (k, title, _h, _s, _n) in enumerate(METRICS):
        ax.text(x0 + (j + 0.5) * col_w, 0.68, SLIDE_TITLE.get(k, title), ha="center",
                va="center", fontsize=10.5, weight="bold", linespacing=1.0)
    ax.plot([0, width], [0.04, 0.04], color=INK, linewidth=1.2)
    ax.plot([0, width], [head_h, head_h], color=INK, linewidth=0.8)
    y, shade, last = head_h, False, None
    for ds, dname, m in rows:
        block = data[ds]
        if ds != last:
            shade = not shade if last else False
            n_rows = sum(1 for r in rows if r[0] == ds)
            if shade:
                ax.add_patch(Rectangle((0, y), width, row_h * n_rows, facecolor="#f2f2f2",
                                       linewidth=0, zorder=0))
            ax.text(0.08, y + row_h / 2, dname, ha="left", va="center", fontsize=11,
                    weight="bold")
            bold = bold_cells(block, [x for x in MODELS if x in block])
            last = ds
        gray = "#6e6e6e" if m == "oracle" else INK
        ax.text(first_w, y + row_h / 2, LABEL[m], ha="left", va="center", fontsize=11,
                color=gray)
        for j, (k, _t, _h, s, n) in enumerate(METRICS):
            v = block[m][k]
            split = x0 + j * col_w + 0.62 * col_w
            if not v:
                ax.text(split, y + row_h / 2, DASH, ha="right", va="center", fontsize=11,
                        color=gray)
                continue
            ax.text(split, y + row_h / 2, "%.*f" % (n, mean(v) * s), ha="right", va="center",
                    fontsize=11, color=gray, weight="bold" if m in bold[k] else "normal")
            sd = sample_std(v)
            if sd is not None:
                ax.text(split + 0.03, y + row_h / 2, "± %.*f" % (n, sd * s), ha="left",
                        va="center", fontsize=8, color="#6e6e6e")
        y += row_h
    ax.plot([0, width], [y, y], color=INK, linewidth=1.2)
    ax.text(0.08, y + 0.4, key or KEY, ha="left", va="center", fontsize=9.5, color="#333333",
            linespacing=1.4)
    return save(fig, out, name)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pipeline", required=True, help="the pipeline folder of the test run")
    p.add_argument("--out", required=True, help="the output folder")
    p.add_argument("--search", help="the folder of the search runs (rung 1 and rung 2)")
    p.add_argument("--model", help="the pipeline folder of the FOSAE runs to score: the "
                   "search winner of each dataset. FOSAE and Random come from it")
    args = p.parse_args(argv)
    style()
    os.makedirs(args.out, exist_ok=True)
    model = args.model if args.model and os.path.isdir(args.model) else None
    for ds, _name in DATASETS:
        if model_folder(args.pipeline, model, ds) == args.pipeline:
            say("note: FOSAE and Random of %s come from %s (no %s/runs.txt under --model)"
                % (ds, args.pipeline, ds))
    data = collect(args.pipeline, model)
    with open(os.path.join(args.out, "main_table.md"), "w") as f:
        f.write(main_table_md(data, model or args.pipeline, args.pipeline))
    write_csv(data, os.path.join(args.out, "main_table.csv"))
    files = ["main_table.md", "main_table.csv"] + fig_table(data, args.out)
    best, chosen = collect_best(args.pipeline, model)
    if chosen:
        with open(os.path.join(args.out, "best_run_table.md"), "w") as f:
            f.write(best_run_md(best, chosen))
        write_csv(best, os.path.join(args.out, "best_run_table.csv"))
        files += ["best_run_table.md", "best_run_table.csv"]
        files += fig_table(best, args.out, "table_best_run", BEST_KEY)
    else:
        say("skip: no best_epoch.json of the runs in <dataset>/runs.txt, so no best run table")
    files += fig_main(data, args.out)
    files += fig_sensitivity(args.pipeline, args.out, model)
    if args.search:
        values = search_values(args.search) if os.path.isdir(args.search) else {}
        if fig_search(values, args.out):
            files += ["fig_search_val.png", "fig_search_val.pdf"]
        else:
            say("skip: no rung-1 best_epoch.json under %s, so no search figure" % args.search)
    command = ".venv-local/bin/python tools/analysis/final_results.py --pipeline %s --out %s" % (
        args.pipeline, args.out)
    for flag in ("model", "search"):
        if getattr(args, flag):
            command += " --%s %s" % (flag, getattr(args, flag))
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("# Final results\n\n    %s\n\n%s\n" % (
            command, "\n".join("- `%s`" % n for n in files)))
    for name in files:
        say("wrote %s" % os.path.join(args.out, name))


if __name__ == "__main__":
    main()
