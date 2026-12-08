#!/usr/bin/env python3
"""Make the 24 configurations of the search of 2026-12-07.

The grid is the grid of the search of 2026-11-27: P, U, zero-suppression,
the temperature schedule and the learning rate, 72 points.

- The indexes 0 to 11 are the 12 configurations of
  `runs/experiments/search_2026_11_27/configs.json`, in the same order.
  Index 0 is the anchor (the zs0 arm). This file makes them again with the
  draw of that search, seed 0.
- The indexes 12 to 23 come from a second balanced draw with the seed
  SECOND_SEED. None of them is a point of the first 12. P and U take each
  value 4 times, each two-valued knob takes each value 6 times, and each
  pair of two-valued knobs fills its four cells with 3 configurations.

KIT runs the indexes 0 to 11 only (`kit_indexes`).

The run has EPOCH=1000 epochs. The zero-suppression arms count their best
epoch from one third of the epochs (333), where zero-suppression starts.
The other arms count from 0. The one run of LONG_EPOCH=3000 epochs counts
from 1000 (`keep_best_from_at`).

This file imports only the standard library.

    python3 runs/experiments/search_2026_12_07/make_configs.py > configs.json
    python3 runs/experiments/search_2026_12_07/make_configs.py \\
        --print-arm-args configs.json [--dataset DS] [--index N ...] \\
        [--seed S] [--epoch E]
"""

import argparse
import importlib.util
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, os.pardir, "search_2026_11_27", "make_configs.py")

EPOCH = 1000
LONG_EPOCH = 3000
SECOND_SEED = 1
STAGE2_TOP = 3
STAGE2_SEEDS = [100, 101]
LONG_SEED = 200
KIT_INDEXES = list(range(12))
KNOBS = ("P", "U", "zerosuppress", "zerosuppress_delay", "max_temperature",
         "min_temperature", "lr")


def _old():
    spec = importlib.util.spec_from_file_location("_search_2026_11_27_configs", OLD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def keep_best_from_at(config, epoch):
    """The epoch where the best-of-val-epoch keeper starts: one third of
    `epoch` for a zero-suppression arm, 0 for the other arms."""
    return epoch // 3 if config["zerosuppress"] > 0 else 0


def _point(config):
    return tuple(config[k] for k in KNOBS)


def _second_draw(old, first, seed):
    """12 balanced configurations with none of the points of `first`."""
    rng = random.Random(seed)
    taken = set(_point(c) for c in first)
    counts = rng.choice(old._corner_counts())
    corners = []
    for corner, n in counts:
        corners.extend([corner] * n)
    rng.shuffle(corners)
    for _ in range(100000):
        p_values = [v for v in old.P_VALUES for _ in range(4)]
        u_values = [v for v in old.U_VALUES for _ in range(4)]
        rng.shuffle(p_values)
        rng.shuffle(u_values)
        rows = [{"P": p, "U": u, "corner": c}
                for p, u, c in zip(p_values, u_values, corners)]
        configs = []
        for row in rows:
            config = {"P": row["P"], "U": row["U"]}
            config.update(old._corner_point(row["corner"]))
            configs.append(config)
        points = [_point(c) for c in configs]
        if len(set(points)) != len(points) or taken & set(points):
            continue
        pairs = {}
        for r in rows:
            pairs[(r["P"], r["U"])] = pairs.get((r["P"], r["U"]), 0) + 1
        if max(pairs.values()) > 2:
            continue
        if not (old._mixed(rows, old.P_VALUES, "P")
                and old._mixed(rows, old.U_VALUES, "U")):
            continue
        return configs
    raise RuntimeError("no second balanced draw for seed {}".format(seed))


def build(second_seed=SECOND_SEED):
    """The content of configs.json."""
    old = _old()
    first = old.draw_configs(seed=0)
    second = _second_draw(old, first, second_seed)
    configs = []
    for index, config in enumerate(first + second):
        config = dict(config)
        config["index"] = index
        config["seed_source"] = 0 if index < 12 else second_seed
        config["keep_best_from"] = keep_best_from_at(config, EPOCH)
        configs.append(config)
    return {"seed": 0, "second_seed": second_seed, "grid_size": 72,
            "epoch": EPOCH, "long_epoch": LONG_EPOCH,
            "kit_indexes": KIT_INDEXES, "stage2_top": STAGE2_TOP,
            "stage2_seeds": STAGE2_SEEDS, "long_seed": LONG_SEED,
            "configs": configs}


def to_arm_args(config, seed=None, epoch=None):
    """The ARM_ARGS words of one configuration for train_rung.sh. The last
    word is SEED: the index, or `seed` when given. `epoch` changes only
    KEEP_BEST_FROM (`keep_best_from_at`)."""
    keep = config["keep_best_from"] if epoch is None \
        else keep_best_from_at(config, epoch)
    parts = ["P={}".format(config["P"]), "U={}".format(config["U"]),
             "LR={}".format(config["lr"]),
             "ZEROSUPPRESS={}".format(config["zerosuppress"])]
    if config["zerosuppress_delay"] is not None:
        parts.append("ZEROSUPPRESS_DELAY={}".format(config["zerosuppress_delay"]))
    parts.append("KEEP_BEST_FROM={}".format(keep))
    parts.append("MAX_TEMPERATURE={}".format(config["max_temperature"]))
    parts.append("MIN_TEMPERATURE={}".format(config["min_temperature"]))
    parts.append("SEED={}".format(config["index"] if seed is None else seed))
    return " ".join(parts)


def indexes_of(data, dataset):
    """The configuration indexes that `dataset` runs."""
    if dataset == "kit3d":
        return list(data["kit_indexes"])
    return [c["index"] for c in data["configs"]]


def arm_args_lines(data, dataset=None, indexes=None, seed=None, epoch=None):
    """One 'index<TAB>U<TAB>ARM_ARGS words' line for each configuration."""
    allowed = indexes_of(data, dataset) if dataset else None
    lines = []
    for config in data["configs"]:
        if allowed is not None and config["index"] not in allowed:
            continue
        if indexes is not None and config["index"] not in indexes:
            continue
        lines.append("{}\t{}\t{}".format(config["index"], config["U"],
                                         to_arm_args(config, seed, epoch)))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--print-arm-args", metavar="CONFIGS_JSON")
    parser.add_argument("--dataset", help="kit3d prints the kit indexes only")
    parser.add_argument("--index", type=int, action="append")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epoch", type=int, default=None)
    args = parser.parse_args()
    if not args.print_arm_args:
        print(json.dumps(build(), indent=2))
        return
    with open(args.print_arm_args) as f:
        data = json.load(f)
    lines = arm_args_lines(data, dataset=args.dataset, indexes=args.index,
                           seed=args.seed, epoch=args.epoch)
    if args.index and len(lines) != len(set(args.index)):
        raise SystemExit("make_configs: an index is not in {} for {}".format(
            args.print_arm_args, args.dataset))
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
