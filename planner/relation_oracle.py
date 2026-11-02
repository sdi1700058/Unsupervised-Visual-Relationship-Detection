#!/usr/bin/env python3
"""The relation oracle: a planner export whose latents are annotated relations.

It gives the ceiling for the thesis question: can a planner use perfect
relations? The state has one bit per ordered object pair and predicate.
A relation holds on frames `begin_fid <= f < end_fid`. The slots follow the
bake order of `slot_of_tid`. The vocabulary is the clip's own predicates, or
the file `--vocabulary`. `decoded_boxes` is `gt_boxes`.

    python3 planner/relation_oracle.py \\
        data/video/vidvrd/annotations/train/ILSVRC2015_train_00005003.json \\
        --out eval/exports/reloracle-5003.npz --max-objects 3
"""

import argparse
import json
import os
import sys

import numpy as np


def vocabulary(doc):
    """Every predicate the clip uses, sorted so the layout is reproducible."""
    return sorted({r["predicate"] for r in doc.get("relation_instances", [])
                   if r.get("predicate")})


def pair_count(num_objs):
    """Ordered pairs of distinct slots. Self-pairs are not represented."""
    return num_objs * (num_objs - 1)


def _pair_index(num_objs):
    """`{(subject_slot, object_slot): position}`, self-pairs excluded."""
    out, i = {}, 0
    for s in range(num_objs):
        for o in range(num_objs):
            if s == o:
                continue
            out[(s, o)] = i
            i += 1
    return out


def slot_of_tid(doc, num_objs):
    """`{tid: slot}` for the whole clip, ranked by box area, frame count, tid.

    This key must stay equal to `model/loaders/vidvrd.py:_slot_order_by_tid`.
    Tracks past `num_objs` get no slot.
    """
    count, area = {}, {}
    for frame in doc.get("trajectories", []):
        for obj in frame or []:
            tid = obj.get("tid")
            if tid is None:
                continue
            b = obj.get("bbox") or {}
            count[tid] = count.get(tid, 0) + 1
            area[tid] = area.get(tid, 0) + (
                max(0, b.get("xmax", 0) - b.get("xmin", 0))
                * max(0, b.get("ymax", 0) - b.get("ymin", 0)))
    ranked = sorted(area, key=lambda t: (-area[t], -count.get(t, 0), str(t)))
    return dict((tid, slot) for slot, tid in enumerate(ranked[:num_objs]))


def states_from_annotation(doc, num_objs, vocab=None):
    """`(states, vocab, stats)` for one clip.

    `states` is `(n_frames, pair_count * len(vocab))` int8. `vocab` defaults to
    the clip's own predicates. Pass one to compare clips bit for bit.
    """
    vocab = list(vocabulary(doc) if vocab is None else vocab)

    n_frames = len(doc.get("trajectories", []))
    pairs = _pair_index(num_objs)
    slots = slot_of_tid(doc, num_objs)
    width = len(pairs) * len(vocab)
    states = np.zeros((n_frames, width), dtype=np.int8)

    index_of = dict((p, i) for i, p in enumerate(vocab))
    stats = {"n_frames": n_frames, "n_predicates": len(vocab),
             "n_pairs": len(pairs), "dropped_unmapped": 0,
             "dropped_unknown_predicate": 0,
             "slot_of_tid": dict((str(k), v) for k, v in slots.items())}

    for r in doc.get("relation_instances", []):
        s_slot = slots.get(r.get("subject_tid"))
        o_slot = slots.get(r.get("object_tid"))
        if s_slot is None or o_slot is None or s_slot == o_slot:
            # A track with no slot: count the relation, do not place it.
            stats["dropped_unmapped"] += 1
            continue
        p = index_of.get(r.get("predicate"))
        if p is None:
            stats["dropped_unknown_predicate"] += 1
            continue
        col = pairs[(s_slot, o_slot)] * len(vocab) + p
        begin = max(0, int(r.get("begin_fid", 0)))
        end = min(n_frames, int(r.get("end_fid", 0)))     # exclusive
        if end > begin:
            states[begin:end, col] = 1

    stats["n_transitions"] = int(sum(
        1 for i in range(n_frames - 1)
        if not np.array_equal(states[i], states[i + 1])))
    return states, vocab, stats


def boxes_from_annotation(doc, num_objs):
    """`(n_frames, num_objs, 4)` boxes in the same slot order as the states."""
    slots = slot_of_tid(doc, num_objs)
    frames = doc.get("trajectories", [])
    out = np.zeros((len(frames), num_objs, 4), dtype=np.float64)
    for f, frame in enumerate(frames):
        for obj in frame or []:
            slot = slots.get(obj.get("tid"))
            if slot is None:
                continue
            b = obj.get("bbox") or {}
            out[f, slot] = [b.get("xmin", 0), b.get("ymin", 0),
                            b.get("xmax", 0), b.get("ymax", 0)]
    return out


def build_export(path, out_path, num_objs, vocab_path=None):
    """Write a planner export whose latents are ground-truth relations."""
    with open(path) as handle:
        doc = json.load(handle)

    vocab = None
    if vocab_path:
        with open(vocab_path) as handle:
            vocab = [line.strip() for line in handle if line.strip()]

    states, vocab, stats = states_from_annotation(
        doc, num_objs=num_objs, vocab=vocab)

    if not vocab or states.shape[1] == 0:
        raise SystemExit(
            "%s annotates no relations, so there is no state to build."
            % path)
    if not stats["n_transitions"]:
        sys.stderr.write(
            "warning: no relation changes anywhere in %s, so this clip holds "
            "no transition for a planner to mine.\n" % path)

    boxes = boxes_from_annotation(doc, num_objs=num_objs)
    video = doc.get("video_id") or os.path.splitext(os.path.basename(path))[0]
    frame_ids = np.array(["%s/%06d" % (video, i) for i in range(len(states))],
                         dtype="U256")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(
        out_path,
        latents=states.astype(np.int8),
        gt_boxes=boxes,
        # A true state decodes to the true boxes of its frame.
        decoded_boxes=boxes,
        n_bits=np.int64(states.shape[1]),
        model_name=np.str_("relation-oracle"),
        # The slot order, so that nothing downstream computes it again.
        slot_of_tid=np.str_(json.dumps(stats["slot_of_tid"])),
        frame_ids=frame_ids,
        predicates=np.array(vocab, dtype="U64"),
        num_objs=np.int64(num_objs),
    )
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("annotation", nargs="+", help="VidVRD/VidOR json")
    ap.add_argument("--out", default=None, help="output npz (single input)")
    ap.add_argument("--out-dir", default=None, help="output dir (many inputs)")
    ap.add_argument("--max-objects", type=int, required=True,
                    help="the number of object slots N")
    ap.add_argument("--vocabulary", default=None,
                    help="one predicate per line, to compare clips directly")
    a = ap.parse_args(argv)

    if len(a.annotation) > 1 and not a.out_dir:
        sys.stderr.write("several inputs need --out-dir\n")
        return 2

    rc = 0
    for path in a.annotation:
        stem = os.path.splitext(os.path.basename(path))[0]
        out = a.out if a.out else os.path.join(a.out_dir, stem + ".npz")
        try:
            stats = build_export(path, out, num_objs=a.max_objects,
                                 vocab_path=a.vocabulary)
        except SystemExit as exc:
            sys.stderr.write("%s\n" % exc)
            rc = 1
            continue
        print("%-40s %3d frames  %3d predicates  %3d pairs  %5d bits  "
              "%3d transitions%s"
              % (stem, stats["n_frames"], stats["n_predicates"],
                 stats["n_pairs"],
                 stats["n_pairs"] * stats["n_predicates"],
                 stats["n_transitions"],
                 ("  (%d relations dropped, no slot)"
                  % stats["dropped_unmapped"])
                 if stats["dropped_unmapped"] else ""))
    return rc


if __name__ == "__main__":
    sys.exit(main())
