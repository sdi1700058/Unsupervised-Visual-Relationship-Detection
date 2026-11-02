#!/usr/bin/env python3
"""One relation-oracle export for a dataset, on the rows of a learned export.

It uses one predicate vocabulary for the whole dataset and the rows of the
learned export. A clip with no relation gets zero bits. The boxes are
letterboxed to the 300 by 200 canvas. `planner/relation_oracle.py` makes the
state of each clip. The number of object slots N defaults to the slots of the
learned export (`gt_boxes.shape[1]`).

    .venv-local/bin/python planner/oracle_source.py <annotation dir> \\
        <learned export.npz> <out.npz> [--max-objects N]
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metrics.sources import clip_of, frame_of  # noqa: E402
from metrics.triplet_eval import letterbox  # noqa: E402
from planner.relation_oracle import (  # noqa: E402
    boxes_from_annotation, states_from_annotation, vocabulary)


def dataset_vocabulary(docs):
    """The sorted union of the predicates of every clip."""
    return sorted(set(p for doc in docs.values() for p in vocabulary(doc)))


def oracle_rows(docs, frame_ids, vocab, num_objs):
    """`(latents, gt_boxes)` of the rows `frame_ids`, boxes on the canvas."""
    width = num_objs * (num_objs - 1) * len(vocab)
    latents = np.zeros((len(frame_ids), width), dtype=np.int8)
    boxes = np.zeros((len(frame_ids), num_objs, 4), dtype=np.float32)
    cache = {}
    for i, fid in enumerate(frame_ids):
        clip, t = clip_of(fid), frame_of(fid)
        if clip not in cache:
            doc = docs[clip]
            states, _, _ = states_from_annotation(doc, num_objs, vocab)
            cache[clip] = (states, boxes_from_annotation(doc, num_objs),
                           doc["width"], doc["height"])
        states, source_boxes, w, h = cache[clip]
        latents[i] = states[t]
        for n in range(num_objs):
            if source_boxes[t, n].any():
                boxes[i, n] = letterbox(source_boxes[t, n], w, h)
    return latents, boxes


def build(annotation_dir, export_path, out_path, num_objs=None):
    """Write the oracle export of the rows of `export_path`. Returns counts.

    `num_objs` defaults to the slots of the learned export.
    """
    export = np.load(export_path)
    frame_ids = [str(f) for f in export["frame_ids"]]
    if num_objs is None:
        num_objs = int(export["gt_boxes"].shape[1])
    clips = sorted(set(clip_of(f) for f in frame_ids))
    docs = {}
    for clip in clips:
        with open(os.path.join(annotation_dir, clip + ".json")) as f:
            docs[clip] = json.load(f)
    vocab = dataset_vocabulary(docs)
    latents, boxes = oracle_rows(docs, frame_ids, vocab, num_objs)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(out_path, latents=latents, gt_boxes=boxes,
                        decoded_boxes=boxes, frame_ids=np.array(frame_ids),
                        n_bits=latents.shape[1], model_name="relation-oracle",
                        predicates=np.array(vocab), num_objs=num_objs,
                        source_export=os.path.abspath(export_path))
    return {"rows": len(frame_ids), "clips": len(clips),
            "vocabulary": len(vocab),
            "nonzero_rows": int((latents.sum(axis=1) > 0).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("annotations")
    ap.add_argument("export")
    ap.add_argument("out")
    ap.add_argument("--max-objects", type=int, default=None,
                    help="the number of object slots N (default: from the export)")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.annotations, a.export, a.out, a.max_objects)))


if __name__ == "__main__":
    main()
