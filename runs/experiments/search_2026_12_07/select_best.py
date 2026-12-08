#!/usr/bin/env python3
"""Choose the configurations of the search of 2026-12-07.

The choice uses the validation loss only: `best_val_BCE` in
`best_epoch.json` of each run. This file never opens `test_metrics.json`.

    top      After rung 1. For each dataset, the `stage2_top` configurations
             with the lowest `best_val_BCE`, and the anchor (index 0) when it
             is not one of them. Prints one 'dataset<TAB>index' line for each
             pick, or with --json the values, the ranking and the picks.
    winner   After rung 2. For each dataset, the pick with the lowest mean
             `best_val_BCE` of its rung-2 seeds (`stage2_seeds`). The rung-1
             run is shown and stays out of the mean, because rung 1 chose
             it for its low value. Prints JSON, and --out writes it to a file.

A run without `best_epoch.json` stops both commands with a status of 1.
With --allow-missing, the commands use the runs that exist and list the
missing ones under "missing".

This file imports only the standard library.

    python3 runs/experiments/search_2026_12_07/select_best.py top \\
        --root out/search-2026-12-07 --dataset se \\
        --configs runs/experiments/search_2026_12_07/configs.json
"""

import argparse
import glob
import json
import math
import os
import sys

# The datasets in the order of submission (KIT first), and the split folder.
TAGS = {"kit3d": "fold-s4", "se": "official", "havid": "official",
        "vidvrd": "official"}
DATASETS = ["kit3d", "se", "havid", "vidvrd"]


class SelectionError(Exception):
    """A run that the choice needs does not exist."""


def run_root(root, stage, dataset, index, seed=None):
    """The folder of one run: root/<stage>/<dataset>/<tag>/cfg<i>[-seed<s>]."""
    name = "cfg{}".format(index) if seed is None \
        else "cfg{}-seed{}".format(index, seed)
    return os.path.join(root, stage, dataset, TAGS[dataset], name)


def run_folder(run):
    """The one training folder under `run`, or None."""
    paths = sorted(glob.glob(os.path.join(run, "rep1", "video", "vidvrd", "*")))
    paths = [p for p in paths if os.path.isdir(p)]
    if len(paths) > 1:
        raise ValueError("{} run folders under {}".format(len(paths), run))
    return paths[0] if paths else None


def best_val(run):
    """`best_val_BCE` of the `best_epoch.json` under `run`, or None. This
    function opens no other file of the run."""
    folder = run_folder(run)
    path = folder and os.path.join(folder, "best_epoch.json")
    if not path or not os.path.isfile(path):
        return None
    with open(path) as f:
        value = float(json.load(f)["best_val_BCE"])
    if not math.isfinite(value):
        raise ValueError("best_val_BCE is not a number in {}".format(path))
    return value


def indexes_of(data, dataset):
    if dataset == "kit3d":
        return list(data["kit_indexes"])
    return [c["index"] for c in data["configs"]]


def anchor_of(data):
    return [c["index"] for c in data["configs"] if c.get("anchor")][0]


def top(root, data, dataset, allow_missing=False):
    """The rung-1 values, the ranking and the picks of one dataset."""
    values, missing = {}, []
    for index in indexes_of(data, dataset):
        value = best_val(run_root(root, "rung1", dataset, index))
        if value is None:
            missing.append(index)
        else:
            values[index] = value
    if missing and not allow_missing:
        raise SelectionError("{}: no best_epoch.json for configuration(s) {}".format(
            dataset, ", ".join(str(i) for i in missing)))
    if not values:
        raise SelectionError("{}: no rung-1 run has a best_epoch.json".format(dataset))
    ranked = sorted(values, key=lambda i: (values[i], i))
    best = ranked[:data["stage2_top"]]
    anchor = anchor_of(data)
    picks = best + ([anchor] if anchor not in best else [])
    return {"dataset": dataset, "values": dict((str(i), values[i]) for i in ranked),
            "ranked": ranked, "top": best, "anchor": anchor,
            "anchor_added": anchor not in best, "picks": picks,
            "missing": missing, "rule": "lowest best_val_BCE of rung 1; "
            "the anchor always goes to rung 2"}


def winner(root, data, dataset, allow_missing=False):
    """The winner of one dataset after rung 2."""
    picks = top(root, data, dataset, allow_missing)["picks"]
    rung1, rung2, means, counts, missing = {}, {}, {}, {}, []
    for index in picks:
        rung1[str(index)] = best_val(run_root(root, "rung1", dataset, index))
        row = []
        for seed in data["stage2_seeds"]:
            value = best_val(run_root(root, "rung2", dataset, index, seed))
            if value is None:
                missing.append("cfg{}-seed{}".format(index, seed))
            row.append(value)
        rung2[str(index)] = row
        have = [v for v in row if v is not None]
        counts[str(index)] = len(have)
        if have:
            means[str(index)] = sum(have) / len(have)
    if missing and not allow_missing:
        raise SelectionError("{}: no best_epoch.json for rung-2 run(s) {}".format(
            dataset, ", ".join(missing)))
    if not means:
        raise SelectionError("{}: no rung-2 run has a best_epoch.json".format(dataset))
    best = min((int(i) for i in means), key=lambda i: (means[str(i)], i))
    runs = [run_folder(run_root(root, "rung1", dataset, best))]
    runs += [run_folder(run_root(root, "rung2", dataset, best, s))
             for s in data["stage2_seeds"]]
    config = [c for c in data["configs"] if c["index"] == best][0]
    return {"dataset": dataset, "finalists": picks, "rung1": rung1,
            "rung2": rung2, "rung2_seeds": data["stage2_seeds"], "mean": means,
            "n_seeds": counts, "winner": best, "winner_config": config,
            "winner_runs": [r for r in runs if r], "missing": missing,
            "rule": "lowest mean best_val_BCE of the rung-2 seeds; "
                    "the rung-1 value is shown and is not in the mean"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    for name in ("top", "winner"):
        one = sub.add_parser(name)
        one.add_argument("--root", required=True)
        one.add_argument("--configs", required=True)
        one.add_argument("--dataset", choices=DATASETS, action="append",
                         help="one dataset (repeat for several), default all")
        one.add_argument("--allow-missing", action="store_true")
        one.add_argument("--out", help="also write the JSON to this file")
        if name == "top":
            one.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.error("name a command: top or winner")
    with open(args.configs) as f:
        data = json.load(f)
    datasets = args.dataset or DATASETS
    choose = top if args.command == "top" else winner
    try:
        result = dict((ds, choose(args.root, data, ds, args.allow_missing))
                      for ds in datasets)
    except (SelectionError, ValueError) as error:
        print("select_best: {}".format(error), file=sys.stderr)
        return 1
    if args.command == "top" and not args.json:
        text = "\n".join("{}\t{}".format(ds, i) for ds in datasets
                         for i in result[ds]["picks"])
    else:
        one = result[datasets[0]] if len(datasets) == 1 else result
        text = json.dumps(one, indent=2, sort_keys=True)
    if args.out:
        folder = os.path.dirname(args.out)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text + "\n")
    print(text)
    for ds in datasets:
        if result[ds]["missing"]:
            print("select_best: {} missing: {}".format(
                ds, " ".join(str(m) for m in result[ds]["missing"])), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
