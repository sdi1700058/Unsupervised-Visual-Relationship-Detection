#!/usr/bin/env python3
"""Decode any latent with the trained decoder of a run.

The standalone decoder of FirstOrderSAE uses the input placeholder of the
autoencoder inside a train-phase switch (`model/model.py:1131-1159`). With the
learning phase fixed to 0 before the model loads, the switch takes the test
branch, and `decode(z)` runs on a latent alone. `model/model.py` does not
change. On 2026-10-30 the decoder of repeat 1 gave the decoded boxes of the
exports of 2026-10-11 on every row of SE, KIT and VidVRD. It gave them on 9352
of 9354 rows of HA-ViD.

    venv/bin/python model/latents/decode_any.py <run_dir> --check <export.npz>
    venv/bin/python model/latents/decode_any.py <run_dir> --latents z.npy --out boxes.npy

The model needs TensorFlow 1.15 (`venv`), so the script runs in a job.
"""

import argparse
import json

import numpy as np


def load_decoder(run_dir):
    """The trained network of `run_dir`, with the learning phase fixed to 0."""
    import model.config  # noqa: F401  (the session exists before the weights load)
    import keras.backend as K
    K.set_learning_phase(0)
    from model.latents.encode import load_model
    return load_model(run_dir)


def decode_boxes(net, latents, batch=1024, to_boxes=None):
    """The decoded boxes of `latents`, `(n, num_objs, 4)`, in batches."""
    if to_boxes is None:
        from model.latents.decode import features_to_bboxes as to_boxes
    z = np.asarray(latents, dtype=np.float32)
    if len(z) == 0:
        raise ValueError("no latent to decode")
    parts = [to_boxes(np.asarray(net.decode(z[i:i + batch])))
             for i in range(0, len(z), batch)]
    return np.concatenate(parts).astype(np.float32)


def check(run_dir, export_path):
    """How many rows of an export the decoder of `run_dir` reproduces."""
    d = np.load(export_path)
    boxes = decode_boxes(load_decoder(run_dir), d["latents"])
    diff = np.abs(boxes - d["decoded_boxes"]).max(axis=(1, 2))
    return {"rows": int(len(diff)), "equal": int((diff == 0).sum()),
            "max_abs_diff": float(diff.max())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--check", help="an export of this run")
    ap.add_argument("--latents", help="a .npy file of latents")
    ap.add_argument("--out", help="the .npy file for the boxes")
    a = ap.parse_args(argv)
    if a.check:
        print(json.dumps(check(a.run_dir, a.check)))
    elif a.latents and a.out:
        np.save(a.out, decode_boxes(load_decoder(a.run_dir), np.load(a.latents)))
    else:
        ap.error("give --check, or --latents and --out")


if __name__ == "__main__":
    main()
