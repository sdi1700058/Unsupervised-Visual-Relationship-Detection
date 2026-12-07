"""The state sources of the evaluation, and the split of each row.

The learned source is the export of a trained run. The random sources are
worst cases made from it (see `SOURCES`). The oracle source is
`planner/oracle_source.py`. Two more random sources start from an oracle
export and keep its rows, frame ids and boxes (see `GT_SOURCES`). The split
of each row comes from `loaded_videos.json` of the training run. To save a
source as an export::

    .venv-local/bin/python metrics/sources.py EXPORT.npz OUT.npz --source random --seed 0
    .venv-local/bin/python metrics/sources.py ORACLE.npz OUT.npz --source gt_values --seed 0
"""

import argparse
import collections
import json
import os

import numpy as np

# random: each bit is 1 with chance 0.5 (the main worst case).
# R1: each bit is 1 with its rate in the learned export.
# R2: the learned rows, shuffled inside each clip.
SOURCES = ("learned", "random", "R1", "R2")
# gt_values: every bit of an oracle export is 1 with chance 0.5.
# gt_objects: the oracle export, with one permutation of the object slots
# for each clip (the predicate and the value of each fact stay).
GT_SOURCES = ("gt_values", "gt_objects")
SEEDS = (0, 1, 2, 3, 4)
# The clip sets of the scorers, and the splits that each one holds. The
# clip set val holds the validation clips only. A grid search and the choice
# of a parameter use val. The final table uses test.
CLIP_SPLITS = {"test": ("test",), "testval": ("test", "val"), "val": ("val",)}
# R2 moves these arrays together with their row.
MOVE_WITH_ROW = ("latents", "decoded_boxes", "bindings", "binding_confidence")


def clip_of(frame_id):
    """The clip of a frame id: everything before the last slash."""
    return str(frame_id).rsplit("/", 1)[0]


def frame_of(frame_id):
    """The frame number of a frame id: the number after the last slash."""
    return int(str(frame_id).rsplit("/", 1)[1])


def read_split(run_dir):
    """`{clip: "train" | "val" | "test"}` from `loaded_videos.json` of a run.

    A clip that is not val or test is train. A wrong train count stops the reader.
    """
    with open(os.path.join(run_dir, "loaded_videos.json")) as f:
        doc = json.load(f)
    info = doc["split_info"]
    out = collections.OrderedDict((str(c), "train") for c in doc["video_ids"])
    for c in info["val_clips"]:
        out[str(c)] = "val"
    for c in info["test_clips"]:
        out[str(c)] = "test"
    n_train = sum(1 for s in out.values() if s == "train")
    if n_train != info["clips"]["train"]:
        raise ValueError("%s: %d train clips, split_info says %d"
                         % (run_dir, n_train, info["clips"]["train"]))
    return dict(out)


def row_split(frame_ids, split_of_clip):
    """The split of each row. A clip with no split stops the function."""
    return np.array([split_of_clip[clip_of(f)] for f in frame_ids])


def clip_transitions(frame_ids):
    """`(pre, suc)`: the row pairs of one clip whose frame numbers differ by 1.

    This is the rule of the training with `STRICT_ADJACENCY=1`.
    """
    pre, suc = [], []
    for i in range(len(frame_ids) - 1):
        a, b = frame_ids[i], frame_ids[i + 1]
        if clip_of(a) == clip_of(b) and frame_of(b) - frame_of(a) == 1:
            pre.append(i)
            suc.append(i + 1)
    return np.array(pre, dtype=int), np.array(suc, dtype=int)


def random_bits(latents, seed):
    """R1: random bits, each bit 1 with its rate in `latents`."""
    z = np.asarray(latents) > 0
    rate = z.mean(axis=0)
    rng = np.random.RandomState(seed)
    return (rng.random_sample(z.shape) < rate[None, :]).astype(np.int8)


def uniform_bits(shape, seed):
    """The random source: each bit 1 with chance 0.5."""
    return np.random.RandomState(seed).randint(0, 2, size=shape).astype(np.int8)


def shuffle_within_clips(frame_ids, seed):
    """R2: a permutation of the rows that keeps each row inside its clip."""
    rng = np.random.RandomState(seed)
    order = np.arange(len(frame_ids))
    groups = collections.OrderedDict()
    for i, f in enumerate(frame_ids):
        groups.setdefault(clip_of(f), []).append(i)
    for rows in groups.values():
        rows = np.array(rows)
        order[rows] = rows[rng.permutation(len(rows))]
    return order


def gt_values(latents, seed):
    """Baseline 1: every bit of `latents` is 1 with chance 0.5.

    The shape and the dtype match `latents`. The draw comes from one
    `np.random.RandomState(seed)`.
    """
    return uniform_bits(np.asarray(latents).shape, seed)


def _slot_pairs(num_objs):
    """`[(s, o), ...]`, the column order of `planner/relation_oracle.py`
    `_pair_index`: every ordered pair of distinct slots, subject major."""
    return [(s, o) for s in range(num_objs) for o in range(num_objs) if s != o]


def gt_objects(latents, frame_ids, num_objs, vocab_size, seed, filled=None):
    """Baseline 2: one permutation of the filled slots for each clip.

    The fact `(v, s, o)` moves to `(v, pi(s), pi(o))`. `pi` comes from one
    `np.random.RandomState(seed)`, one draw for each clip, the clips in
    sorted order. `filled` is a rows by slots bool array: a slot is filled
    in a clip when any row of the clip has it filled. With `filled=None`,
    every slot is filled. Unfilled slots never move.

    Returns `(latents_new, identity_clips)`. `identity_clips` counts the
    clips whose `pi` is the identity.
    """
    latents = np.asarray(latents)
    n_rows, width = latents.shape
    frame_ids = [str(f) for f in frame_ids]
    if filled is None:
        filled = np.ones((n_rows, num_objs), dtype=bool)
    else:
        filled = np.asarray(filled, dtype=bool)

    pairs = _slot_pairs(num_objs)
    if width != len(pairs) * vocab_size:
        raise ValueError(
            "latents has width %d, not %d slots x %d pairs x %d predicates "
            "= %d" % (width, num_objs, len(pairs), vocab_size,
                     len(pairs) * vocab_size))
    pair_index = dict((p, i) for i, p in enumerate(pairs))

    rows_of_clip = collections.OrderedDict()
    for i, f in enumerate(frame_ids):
        rows_of_clip.setdefault(clip_of(f), []).append(i)

    rng = np.random.RandomState(seed)
    latents_new = np.array(latents, copy=True)
    identity_clips = 0
    for clip in sorted(rows_of_clip):
        rows = rows_of_clip[clip]
        filled_slots = [s for s in range(num_objs) if filled[rows, s].any()]
        m = len(filled_slots)
        order = rng.permutation(m)
        pi = np.arange(num_objs)
        for k in range(m):
            pi[filled_slots[k]] = filled_slots[order[k]]
        if np.array_equal(pi, np.arange(num_objs)):
            identity_clips += 1
            continue
        colperm = np.empty(width, dtype=np.int64)
        for pair_idx, (s, o) in enumerate(pairs):
            new_pair_idx = pair_index[(pi[s], pi[o])]
            colperm[pair_idx * vocab_size:(pair_idx + 1) * vocab_size] = \
                np.arange(new_pair_idx * vocab_size,
                         (new_pair_idx + 1) * vocab_size)
        latents_new[np.ix_(rows, colperm)] = latents[rows]
    return latents_new, identity_clips


def load_oracle_source(oracle_path, source, seed):
    """The arrays of an oracle export, with `latents` replaced by `source`.

    Adds `source` and `seed`, and `identity_clips` for `gt_objects`. The
    `filled` slots of `gt_objects` come from the boxes of the oracle export
    (`planner/oracle_source.py` `build`): a slot is filled in a row when its
    box is not all zero.
    """
    if source not in GT_SOURCES:
        raise ValueError("source %r is not one of %r" % (source, GT_SOURCES))
    d = np.load(oracle_path)
    out = dict((k, d[k]) for k in d.files)
    out["frame_ids"] = np.array([str(f) for f in d["frame_ids"]])
    if source == "gt_values":
        out["latents"] = gt_values(d["latents"], seed)
    else:
        boxes = d["gt_boxes"]
        filled = np.abs(boxes).sum(axis=2) > 0
        num_objs = int(d["num_objs"]) if "num_objs" in d.files else boxes.shape[1]
        vocab_size = len(d["predicates"])
        latents_new, identity_clips = gt_objects(
            d["latents"], out["frame_ids"], num_objs, vocab_size, seed,
            filled=filled)
        out["latents"] = latents_new
        out["identity_clips"] = identity_clips
    out["source"] = source
    out["seed"] = seed
    return out


def load_source(export_path, source="learned", seed=0):
    """The arrays of one source, made from a learned export, plus `source`
    and `seed`. `random` and R1 have no `decoded_boxes`: decode them with
    `model/latents/decode_any.py`."""
    if source not in SOURCES:
        raise ValueError("source %r is not one of %r" % (source, SOURCES))
    d = np.load(export_path)
    out = dict((k, d[k]) for k in d.files)
    out["frame_ids"] = np.array([str(f) for f in d["frame_ids"]])
    if source == "random":
        out["latents"] = uniform_bits(d["latents"].shape, seed)
        out.pop("decoded_boxes", None)
    elif source == "R1":
        out["latents"] = random_bits(d["latents"], seed)
        out.pop("decoded_boxes", None)
    elif source == "R2":
        perm = shuffle_within_clips(out["frame_ids"], seed)
        for key in MOVE_WITH_ROW:
            if key in out:
                out[key] = out[key][perm]
    out["source"] = source
    out["seed"] = seed
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Save one source as an export file.")
    ap.add_argument("export", help="a learned export, or an oracle export "
                    "for --source gt_values or gt_objects")
    ap.add_argument("out")
    ap.add_argument("--source", default="random", choices=SOURCES + GT_SOURCES)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.source in GT_SOURCES:
        out = load_oracle_source(a.export, a.source, a.seed)
    else:
        out = load_source(a.export, a.source, a.seed)
    np.savez_compressed(a.out, **out)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
