"""The state sources of the evaluation, and the split of each row.

The design is sections 2.1 to 2.3 of
`workbench/notes/plans/2026-10-30-evaluation-design.md`. The learned source is
an export of a trained run. `random` is the main worst case (DECISIONS
2026-11-01): each bit is 1 with chance 0.5. R1 draws each bit at its rate in
the learned export. R2 shuffles the rows inside each clip, and the latents,
the bindings and the decoded boxes move together. The oracle source is
`planner/oracle_source.py`. A source can be saved as an export, for the
commands that read an export file::

    .venv-local/bin/python metrics/sources.py EXPORT.npz OUT.npz --source random --seed 0

The split of each row comes from `loaded_videos.json` of the training run,
because an export holds no split. numpy and the standard library, Python 3.6.
"""

import argparse
import collections
import json
import os

import numpy as np

SOURCES = ("learned", "random", "R1", "R2")
SEEDS = (0, 1, 2, 3, 4)
MOVE_WITH_ROW = ("latents", "decoded_boxes", "bindings", "binding_confidence")


def clip_of(frame_id):
    """The clip of a frame id: everything before the last slash."""
    return str(frame_id).rsplit("/", 1)[0]


def frame_of(frame_id):
    """The frame number of a frame id: the number after the last slash."""
    return int(str(frame_id).rsplit("/", 1)[1])


def read_split(run_dir):
    """`{clip: "train" | "val" | "test"}` from the manifest of a training run.

    The val and test clips come from `split_info`. Every other clip of
    `video_ids` is a train clip. A train count that differs from
    `split_info.clips.train` stops the reader.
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

    This is the strict rule of the training (`STRICT_ADJACENCY=1`).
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


def load_source(export_path, source="learned", seed=0):
    """The arrays of one source, made from a learned export.

    The keys are the keys of the export, plus `source` and `seed`. `random`
    and R1 have no `decoded_boxes`, because no frame made their latents. The evaluations decode
    them with `model/latents/decode_any.py`.
    """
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
    ap.add_argument("export")
    ap.add_argument("out")
    ap.add_argument("--source", default="random", choices=SOURCES)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    np.savez_compressed(a.out, **load_source(a.export, a.source, a.seed))
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
