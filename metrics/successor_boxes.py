#!/usr/bin/env python3
"""The box error of successor prediction (Cube-Space AE "Succ.", in boxes).

Spec section 5.1. `write_predictions` stores the predicted, the start and the
true successor latents of the known test transitions, stacked in one `.npy`.
`runs/eval/successor_decode.sbatch` decodes the stack with the trained
decoder. `errors` compares the decoded boxes with the true boxes of the
successor frames::

    .venv-local/bin/python metrics/successor_boxes.py write --dataset se \\
        --export E.npz --run RUN_DIR --out DIR
    sbatch --export=ALL,RUN=RUN_DIR,STACK=DIR/stack.npy runs/eval/successor_decode.sbatch
    .venv-local/bin/python metrics/successor_boxes.py score --pred DIR/pred.npz \\
        --decoded DIR/stack_boxes.npy --export E.npz

numpy and the standard library, Python 3.6.
"""

import argparse
import json
import os

import numpy as np

from metrics import successor as sp
from metrics.action_labels import labels_for
from metrics.sources import load_source, read_split, row_split


def write_predictions(dataset, export, run_dir, out_dir, unit="segment",
                      rule="union", labels=None):
    """Write `pred.npz` and `stack.npy` (z_hat, then z0, then z1)."""
    src = load_source(export, "learned")
    f = list(src["frame_ids"])
    if labels is None:
        labels = labels_for(dataset, f)
    split = row_split(f, read_split(run_dir))
    z = np.asarray(src["latents"]).astype(np.int8)
    pre, suc, act = sp.TRANSITIONS[unit](f, labels)
    train, test = split[pre] == "train", split[pre] == "test"
    eff = sp.learn_effects(z[pre[train]], z[suc[train]], act[train], rule)
    z_hat, known = sp.predict(z[pre[test]], act[test], eff)
    keep_pre, keep_suc = pre[test][known], suc[test][known]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "pred.npz")
    np.savez(path, z_hat=z_hat[known], pre=keep_pre, suc=keep_suc)
    np.save(os.path.join(out_dir, "stack.npy"),
            np.concatenate([z_hat[known], z[keep_pre], z[keep_suc]]))
    return path


def box_error(pred, true):
    """Mean absolute pixel difference of each box coordinate, over the slots
    that hold a true box."""
    has = np.abs(true).sum(axis=-1) > 0
    if not has.any():
        return None
    return float(np.abs(pred - true)[has].mean())


def errors(pred_npz, decoded_npy, export):
    """`{"model", "no_change", "decoder"}` box errors against the true boxes."""
    p = np.load(pred_npz)
    boxes = np.load(decoded_npy)
    n = len(p["suc"])
    if len(boxes) != 3 * n:
        raise ValueError("the decoded stack holds %d rows, not 3 x %d" % (len(boxes), n))
    true = np.load(export)["gt_boxes"][p["suc"]]
    return {"model": box_error(boxes[:n], true),
            "no_change": box_error(boxes[n:2 * n], true),
            "decoder": box_error(boxes[2 * n:], true)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    w = sub.add_parser("write")
    w.add_argument("--dataset", required=True, choices=("se", "havid", "kit"))
    w.add_argument("--export", required=True)
    w.add_argument("--run", required=True)
    w.add_argument("--unit", default="segment", choices=sp.UNITS)
    w.add_argument("--rule", default="union", choices=sp.RULES)
    w.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--pred", required=True)
    s.add_argument("--decoded", required=True)
    s.add_argument("--export", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "write":
        print(write_predictions(a.dataset, a.export, a.run, a.out,
                                unit=a.unit, rule=a.rule))
    elif a.cmd == "score":
        print(json.dumps(errors(a.pred, a.decoded, a.export)))
    else:
        ap.error("give write or score")


if __name__ == "__main__":
    main()
