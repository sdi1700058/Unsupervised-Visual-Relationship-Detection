#!/usr/bin/env python3
"""Draw the hyperparameter configurations for the search of 2026-11-27.

The full grid holds P, U, zero-suppression, the temperature schedule and
the learning rate: 3 x 3 x 2 x 2 x 2 = 72 points. `draw_configs` draws
12 balanced points with one seed, so the same seed always draws the same
12 configurations in the same order:

- P and U take each of their three values in 4 configurations.
- Zero-suppression, the temperature schedule and the learning rate take
  each of their two values in 6 configurations. Every pair of these
  three knobs fills its four cells with 3 configurations each, so no two
  knobs lock together. All eight corners of the three knobs run.
- A level of P or U never holds one value of a two-valued knob only, and
  a pair of P and U holds 2 configurations at most.
- Index 0 is the anchor: the zs0 grid of 2026-10-30, with P 20, U 40,
  learning rate 0.001, zero-suppression 0 and temperature 1 to 0.7.

`submit.sh` trains all 12 on each dataset. Each run gets its index as the
training SEED (`model/train/seeding.py`). SEED seeds `random`, numpy and
the TensorFlow graph. A rerun on a GPU can still differ, and this is not
tested. The second stage reruns the two best configurations of a dataset
with the seeds in `stage2_seeds` (see `select_best.py`).

This file imports only the standard library, so it loads without
TensorFlow and without the `model` package.

    python3 runs/experiments/search_2026_11_27/make_configs.py > configs.json
    python3 runs/experiments/search_2026_11_27/make_configs.py \\
        --print-arm-args configs.json [--index N ...] [--seed S]
"""

import argparse
import functools
import itertools
import json
import random

P_VALUES = [10, 20, 40]
U_VALUES = [20, 40, 80]
# Zero-suppression off, or on at 0.1 from one third of EPOCH=3000, as the
# arms zs0 and zsD0.1 of the grid of 2026-10-30 read it: ZEROSUPPRESS_DELAY
# is the fraction of EPOCH, and KEEP_BEST_FROM is the epoch where the
# best-of-val-epoch keeper starts counting.
ZS_VALUES = [
    {"zerosuppress": 0.0, "zerosuppress_delay": None, "keep_best_from": 0},
    {"zerosuppress": 0.1, "zerosuppress_delay": 0.3333, "keep_best_from": 1000},
]
TEMP_VALUES = [
    {"max_temperature": 1.0, "min_temperature": 0.7},
    {"max_temperature": 5.0, "min_temperature": 0.5},
]
LR_VALUES = [0.001, 0.0003]

# The anchor is the zs0 grid of 2026-10-30. Its three two-valued knobs
# all sit at their first value, so its corner is (0, 0, 0).
ANCHOR_P = 20
ANCHOR_U = 40
ANCHOR_CORNER = (0, 0, 0)

STAGE2_TOP = 2
STAGE2_SEEDS = [100, 101]
N_CONFIGS = 12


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


@functools.lru_cache(maxsize=None)
def _corner_counts():
    """Every way to run the eight corners of the three two-valued knobs
    12 times, so that each knob takes each value 6 times and every pair of
    knobs fills its four cells with 3 runs each. Each corner runs at least
    once, and the anchor corner runs at least once. Two ways remain: the
    even corners run twice and the odd corners once, or the other way.
    """
    corners = list(itertools.product((0, 1), repeat=3))
    ways = []
    for counts in itertools.product(range(4), repeat=len(corners)):
        if sum(counts) != N_CONFIGS or min(counts) < 1:
            continue
        ok = True
        for a, b in itertools.combinations(range(3), 2):
            for va, vb in itertools.product((0, 1), repeat=2):
                cell = sum(n for corner, n in zip(corners, counts)
                           if corner[a] == va and corner[b] == vb)
                ok = ok and cell == 3
        if ok:
            ways.append(tuple(zip(corners, counts)))
    return ways


def _corner_point(corner):
    """The zero-suppression, temperature and learning rate of one corner."""
    point = {}
    point.update(ZS_VALUES[corner[0]])
    point.update(TEMP_VALUES[corner[1]])
    point["lr"] = LR_VALUES[corner[2]]
    return point


def _mixed(rows, levels, key):
    """True when every level of `key` holds both values of each knob."""
    for level in levels:
        group = [r for r in rows if r[key] == level]
        for position in range(3):
            if len(set(r["corner"][position] for r in group)) < 2:
                return False
    return True


def _try_once(rng, corners):
    """One random assignment of P and U to the corners, or None."""
    p_values = [10] * 4 + [20] * 3 + [40] * 4
    u_values = [20] * 4 + [40] * 3 + [80] * 4
    rng.shuffle(p_values)
    rng.shuffle(u_values)
    rows = [{"P": ANCHOR_P, "U": ANCHOR_U, "corner": ANCHOR_CORNER}]
    for p, u, corner in zip(p_values, u_values, corners):
        rows.append({"P": p, "U": u, "corner": corner})
    seen = set((r["P"], r["U"], r["corner"]) for r in rows)
    if len(seen) != len(rows):
        return None
    pairs = {}
    for r in rows:
        pairs[(r["P"], r["U"])] = pairs.get((r["P"], r["U"]), 0) + 1
    if max(pairs.values()) > 2:
        return None
    if not (_mixed(rows, P_VALUES, "P") and _mixed(rows, U_VALUES, "U")):
        return None
    return rows


def draw_configs(seed=0):
    """Draw the 12 balanced configurations with `seed`.

    Each configuration carries `seed_source`, the seed of this draw, and
    `index`, its place in the draw. `submit.sh` uses the index as the
    training SEED. Index 0 is the anchor and carries `anchor` true.
    """
    rng = random.Random(seed)
    counts = rng.choice(_corner_counts())
    corners = []
    for corner, n in counts:
        corners.extend([corner] * n)
    corners.remove(ANCHOR_CORNER)
    rng.shuffle(corners)

    rows = None
    for _ in range(100000):
        rows = _try_once(rng, corners)
        if rows is not None:
            break
    if rows is None:
        raise RuntimeError("no balanced draw found for seed {}".format(seed))

    out = []
    for index, row in enumerate(rows):
        config = {"P": row["P"], "U": row["U"]}
        config.update(_corner_point(row["corner"]))
        config["index"] = index
        config["seed_source"] = seed
        if index == 0:
            config["anchor"] = True
        out.append(config)
    return out


def to_arm_args(config, seed=None):
    """The ARM_ARGS words of one configuration, as
    workbench/scripts/train/train_rung.sh reads them.

    The last word is SEED. It is the draw index of the configuration, or
    `seed` when the caller gives one, as the second stage does. SEED makes
    `model/train/seeding.py` seed this run, and `aux.json` records it
    (`model/train/strips.py`).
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
    parts.append("SEED={}".format(config["index"] if seed is None else seed))
    return " ".join(parts)


def arm_args_lines(data, indexes=None, seed=None):
    """One 'index<TAB>ARM_ARGS words' line for each configuration of `data`,
    only the configurations in `indexes` when given."""
    lines = []
    for config in data["configs"]:
        if indexes is not None and config["index"] not in indexes:
            continue
        lines.append("{}\t{}".format(config["index"],
                                     to_arm_args(config, seed=seed)))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seed", type=int, default=None,
                        help="the seed of the draw (default 0), or, with "
                             "--print-arm-args, the SEED word of every line")
    parser.add_argument("--print-arm-args", metavar="CONFIGS_JSON",
                        help="read CONFIGS_JSON and print one tab-separated "
                             "line of 'index<TAB>ARM_ARGS words' per "
                             "configuration, for submit.sh to read")
    parser.add_argument("--index", type=int, action="append",
                        help="with --print-arm-args, print only this index "
                             "(repeat the option for several)")
    args = parser.parse_args()

    if args.print_arm_args:
        with open(args.print_arm_args) as f:
            data = json.load(f)
        lines = arm_args_lines(data, indexes=args.index, seed=args.seed)
        if args.index and len(lines) != len(set(args.index)):
            raise SystemExit("make_configs: an index is not in {}".format(
                args.print_arm_args))
        for line in lines:
            print(line)
        return

    seed = 0 if args.seed is None else args.seed
    configs = draw_configs(seed=seed)
    print(json.dumps({"seed": seed, "grid_size": len(full_grid()),
                       "stage2_top": STAGE2_TOP, "stage2_seeds": STAGE2_SEEDS,
                       "configs": configs}, indent=2))


if __name__ == "__main__":
    main()
