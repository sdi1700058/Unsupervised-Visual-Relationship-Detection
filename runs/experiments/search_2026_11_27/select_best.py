#!/usr/bin/env python3
"""Choose the best configuration of the search of 2026-11-27.

The choice uses the validation loss only. The key is `best_val_BCE` in
`best_epoch.json` of each run. This file never opens `test_metrics.json`,
so no test number enters the choice.

    top      After the first stage. Print one 'dataset<TAB>index' line for
             each of the two best configurations of each dataset. The
             second stage of `submit.sh` reads these lines.
    winner   After the second stage. Print, as JSON, the winner of each
             dataset. The winner has the lowest mean of `best_val_BCE`
             over three runs: the run of the first stage and the two
             reruns with the seeds in `stage2_seeds`.

Both commands stop with a status of 1 when a run has no `best_epoch.json`.
A run that reached its time limit leaves no `best_epoch.json`, because the
signal handler saves the last weights and skips the restore of the best
ones. A missing run is therefore an error and not a silent gap. Only
`top --allow-missing` ranks the runs that exist.

This file imports only the standard library.

    python3 runs/experiments/search_2026_11_27/select_best.py top \\
        --root out/search-2026-11-27 --configs \\
        runs/experiments/search_2026_11_27/configs.json
"""

import argparse
import glob
import json
import math
import os
import sys

# The dataset and the split folder of each dataset, as in submit.sh.
DATASETS = [("se", "official"), ("havid", "official"),
            ("vidvrd", "official"), ("kit3d", "fold-s4")]


class SelectionError(Exception):
    """A run that the choice needs does not exist."""


def run_root(root, dataset, split_tag, index, seed=None):
    """The folder of one run, as submit.sh makes it. The second stage has
    its own folder, so it never mixes with the first stage."""
    if seed is None:
        return os.path.join(root, dataset, split_tag, "cfg{}".format(index))
    return os.path.join(root, "stage2", dataset, split_tag,
                        "cfg{}-seed{}".format(index, seed))


def best_val(run_folder):
    """`best_val_BCE` of the only `best_epoch.json` under `run_folder`, or
    None when the run has none. The file name is the whole interface: this
    function opens no other file of the run."""
    pattern = os.path.join(run_folder, "rep1", "video", "vidvrd", "*",
                           "best_epoch.json")
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None
    if len(paths) > 1:
        raise ValueError("{} best_epoch.json files under {}".format(
            len(paths), run_folder))
    with open(paths[0]) as f:
        value = float(json.load(f)["best_val_BCE"])
    if not math.isfinite(value):
        raise ValueError("best_val_BCE is not a number in {}".format(paths[0]))
    return value


def _stage1_values(root, data, dataset, split_tag, allow_missing):
    values, missing = {}, []
    for config in data["configs"]:
        index = config["index"]
        value = best_val(run_root(root, dataset, split_tag, index))
        if value is None:
            missing.append(index)
        else:
            values[index] = value
    if missing and not allow_missing:
        raise SelectionError(
            "{}: no best_epoch.json for configuration(s) {}".format(
                dataset, ", ".join(str(i) for i in missing)))
    return values


def top_indices(root, data, dataset, split_tag, allow_missing=False):
    """The `stage2_top` best configurations of one dataset, lowest
    `best_val_BCE` first. A tie goes to the lower index."""
    values = _stage1_values(root, data, dataset, split_tag, allow_missing)
    top = data["stage2_top"]
    if len(values) < top:
        raise SelectionError("{}: only {} run(s) have a best_epoch.json".format(
            dataset, len(values)))
    ranked = sorted(values, key=lambda index: (values[index], index))
    return ranked[:top]


def winner(root, data, dataset, split_tag):
    """The winner of one dataset after the second stage.

    The mean is over the run of the first stage and the reruns with each
    seed of `stage2_seeds`. The function returns the top indices, every
    value, every mean and the winner, so the choice can be checked.
    """
    top = top_indices(root, data, dataset, split_tag)
    values, means = {}, {}
    for index in top:
        row = [best_val(run_root(root, dataset, split_tag, index))]
        for seed in data["stage2_seeds"]:
            row.append(best_val(run_root(root, dataset, split_tag, index, seed)))
        if any(v is None for v in row):
            raise SelectionError(
                "{}: configuration {} lacks a run of the second stage".format(
                    dataset, index))
        values[str(index)] = row
        means[str(index)] = sum(row) / len(row)
    best = min(top, key=lambda index: (means[str(index)], index))
    return {"dataset": dataset, "top": top, "values": values,
            "mean": means, "winner": best}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    for name in ("top", "winner"):
        one = sub.add_parser(name)
        one.add_argument("--root", required=True,
                         help="the folder of the search, out/search-2026-11-27")
        one.add_argument("--configs", required=True, help="configs.json")
        if name == "top":
            one.add_argument("--allow-missing", action="store_true",
                             help="rank the runs that exist")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.error("name a command: top or winner")

    with open(args.configs) as f:
        data = json.load(f)
    try:
        if args.command == "top":
            lines = []
            for dataset, split_tag in DATASETS:
                for index in top_indices(args.root, data, dataset, split_tag,
                                         allow_missing=args.allow_missing):
                    lines.append("{}\t{}".format(dataset, index))
            print("\n".join(lines))
        else:
            result = dict((dataset, winner(args.root, data, dataset, split_tag))
                          for dataset, split_tag in DATASETS)
            print(json.dumps({"winners": result}, indent=2, sort_keys=True))
    except (SelectionError, ValueError) as error:
        print("select_best: {}".format(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
