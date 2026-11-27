#!/usr/bin/env python3
"""Draw hyperparameter configurations for the search of 2026-11-27.

The full grid holds P, U, zero-suppression, the temperature schedule and
the learning rate: 3 x 3 x 2 x 2 x 2 = 72 points. `draw_configs` draws 12
of them with one seed, so the same seed always draws the same 12
configurations. `submit.sh` trains all 12 on each dataset, each with its
own index as the training SEED (`model/train/seeding.py`).

This file imports only the standard library, so it loads without
TensorFlow and without the `model` package.

    python3 runs/experiments/search_2026_11_27/make_configs.py > configs.json
    python3 runs/experiments/search_2026_11_27/make_configs.py \\
        --print-arm-args configs.json
"""

import argparse
import itertools
import json
import random

P_VALUES = [10, 20, 40]
U_VALUES = [20, 40, 80]
# Zero-suppression off, or on at 0.1 from one third of EPOCH=3000, as
# workbench/scripts/train/grid_2026_10_30.sh arms zs0 and zsD0.1 read it:
# ZEROSUPPRESS_DELAY is the fraction of EPOCH, and KEEP_BEST_FROM is the
# epoch where the best-of-val-epoch keeper starts counting.
ZS_VALUES = [
    {"zerosuppress": 0.0, "zerosuppress_delay": None, "keep_best_from": 0},
    {"zerosuppress": 0.1, "zerosuppress_delay": 0.3333, "keep_best_from": 1000},
]
TEMP_VALUES = [
    {"max_temperature": 1.0, "min_temperature": 0.7},
    {"max_temperature": 5.0, "min_temperature": 0.5},
]
LR_VALUES = [0.001, 0.0003]


def full_grid():
    """Every point of the grid, in one fixed order."""
    points = []
    for p, u, zs, temp, lr in itertools.product(
            P_VALUES, U_VALUES, ZS_VALUES, TEMP_VALUES, LR_VALUES):
        point = {"P": p, "U": u, "lr": lr}
        point.update(zs)
        point.update(temp)
        points.append(point)
    return points


def draw_configs(n=12, seed=0):
    """Draw `n` configurations from the full grid with `seed`.

    Each configuration carries `seed_source`, the seed of this draw, and
    `index`, its place in the draw. `submit.sh` uses the index as the
    training SEED, so a rerun of one index gives the same weights.
    """
    grid = full_grid()
    rng = random.Random(seed)
    chosen = rng.sample(grid, n)
    out = []
    for index, point in enumerate(chosen):
        config = dict(point)
        config["index"] = index
        config["seed_source"] = seed
        out.append(config)
    return out


def to_arm_args(config):
    """The ARM_ARGS words of one configuration, as
    workbench/scripts/train/train_rung.sh reads them.

    The last word is SEED, set to the configuration's draw index, so
    that `model/train/seeding.py` seeds this run, and `aux.json` records
    which configuration it trained (`model/train/strips.py`).
    """
    parts = [
        "P={}".format(config["P"]),
        "U={}".format(config["U"]),
        "LR={}".format(config["lr"]),
        "ZEROSUPPRESS={}".format(config["zerosuppress"]),
    ]
    if config["zerosuppress_delay"] is not None:
        parts.append("ZEROSUPPRESS_DELAY={}".format(config["zerosuppress_delay"]))
    parts.append("KEEP_BEST_FROM={}".format(config["keep_best_from"]))
    parts.append("MAX_TEMPERATURE={}".format(config["max_temperature"]))
    parts.append("MIN_TEMPERATURE={}".format(config["min_temperature"]))
    parts.append("SEED={}".format(config["index"]))
    return " ".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=12,
                        help="how many configurations to draw")
    parser.add_argument("--seed", type=int, default=0,
                        help="the seed of the draw")
    parser.add_argument("--print-arm-args", metavar="CONFIGS_JSON",
                        help="read CONFIGS_JSON and print one tab-separated "
                             "line of 'index<TAB>ARM_ARGS words' per "
                             "configuration, for submit.sh to read")
    args = parser.parse_args()

    if args.print_arm_args:
        with open(args.print_arm_args) as f:
            data = json.load(f)
        for config in data["configs"]:
            print("{}\t{}".format(config["index"], to_arm_args(config)))
        return

    configs = draw_configs(n=args.n, seed=args.seed)
    print(json.dumps({"seed": args.seed, "grid_size": len(full_grid()),
                       "configs": configs}, indent=2))


if __name__ == "__main__":
    main()
