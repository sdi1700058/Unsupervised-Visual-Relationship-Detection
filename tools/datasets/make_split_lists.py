#!/usr/bin/env python3
"""Write the official val and test lists of SE and VidVRD.

`model/train/strips.py` reads `SPLIT_VAL_FILE` and `SPLIT_TEST_FILE`. Each file
is read by `read_clip_list` in `model/loaders/split.py`. The design is section
2.2 of `workbench/notes/plans/2026-10-30-evaluation-design.md`.

- SE: the test clips are the clips from SSv2 validation, as Migimatsu and
  Bohg 2022 did. The val clips are a seeded 15 % of the other clips.
- VidVRD: the test clips are the official test clips that pass the filters
  of the bake. The val clips are a seeded draw of 7 train clips.

    python3 tools/datasets/make_split_lists.py se \\
        --ids workbench/scripts/train/rung_ids/se-f6.txt \\
        --validation data/video/ssv2/raw/validation.json \\
        --out workbench/scripts/train/split_lists
    python3 tools/datasets/make_split_lists.py vidvrd \\
        --ids workbench/scripts/train/rung_ids/vidvrd-fresh.txt \\
        --test workbench/scripts/train/rung_ids/vidvrd-official-test124.txt \\
        --out workbench/scripts/train/split_lists

Standard library only, Python 3.6.
"""

import argparse
import json
import os
import random


def _read(path):
    with open(path) as f:
        return [line.strip() for line in f
                if line.strip() and not line.lstrip().startswith("#")]


def se_official(clip_ids, validation_ids, val_share=0.15, seed=0):
    """`(val, test)`: test = the clips in SSv2 validation, val = a seeded share
    of the other clips. Both keep the order of `clip_ids`."""
    test = [c for c in clip_ids if c in validation_ids]
    rest = [c for c in clip_ids if c not in validation_ids]
    n_val = int(round(val_share * len(rest)))
    chosen = set(random.Random(seed).sample(rest, n_val))
    return [c for c in rest if c in chosen], test


def vidvrd_official(train_ids, test_ids, n_val=7, seed=0):
    """`(val, test)`: test = the official test pool, val = a seeded draw of
    `n_val` train clips."""
    both = sorted(set(train_ids) & set(test_ids))
    if both:
        raise ValueError("%d clips are in train and in the test pool, for "
                         "example %r" % (len(both), both[0]))
    chosen = set(random.Random(seed).sample(list(train_ids), n_val))
    return [c for c in train_ids if c in chosen], list(test_ids)


def _write(path, ids, note):
    with open(path, "w") as f:
        f.write("# %s\n" % note)
        f.write("".join(c + "\n" for c in ids))
    print("wrote %s, %d clips" % (path, len(ids)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", choices=("se", "vidvrd"))
    ap.add_argument("--ids", required=True)
    ap.add_argument("--validation", help="SSv2 validation.json (se)")
    ap.add_argument("--test", help="the official test pool (vidvrd)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    ids = _read(a.ids)
    if a.dataset == "se":
        with open(a.validation) as f:
            validation = set(str(r["id"]) for r in json.load(f))
        val, test = se_official(ids, validation, seed=a.seed)
        note = "SE official split, make_split_lists.py seed %d" % a.seed
    else:
        val, test = vidvrd_official(ids, _read(a.test), seed=a.seed)
        note = "VidVRD official split, make_split_lists.py seed %d" % a.seed
    _write(os.path.join(a.out, "%s-official-val.txt" % a.dataset), val, note)
    _write(os.path.join(a.out, "%s-official-test.txt" % a.dataset), test, note)


if __name__ == "__main__":
    main()
