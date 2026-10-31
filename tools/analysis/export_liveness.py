#!/usr/bin/env python3
"""The liveness of FOSAE exports: bits on, distinct latents and self-pairs.

A latent is dead when no bit is on in any frame. 17 of the 32 runs with
zero-suppression above 0 ended with a dead latent, and 0 of the 30 runs
without it (measured from `val_activation`). So every export gets this check
before an evaluation reads it.

    .venv-local/bin/python tools/analysis/export_liveness.py \\
        --list <file with one npz path on each line> --out <folder>

numpy and the standard library, Python 3.6.
"""

import argparse
import json
import os

import numpy as np


def liveness(latents, bindings):
    """The liveness numbers of one export (see the module docstring)."""
    z = np.asarray(latents) > 0
    on = z.sum(axis=1)
    b = np.asarray(bindings)
    self_pairs = (b[:, :, 0] == b[:, :, 1]).sum(axis=1)
    return {
        "rows": int(len(z)),
        "bits": int(z.shape[1]),
        "bits_on_mean": float(on.mean()),
        "zero_frames": float((on == 0).mean()),
        "distinct_latents": int(len(np.unique(z, axis=0))),
        "self_pair_units_mean": float(self_pairs.mean()),
        "dead": bool(on.max() == 0),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.list) as f:
        paths = [line.strip() for line in f if line.strip()]
    rows = []
    for path in paths:
        d = np.load(path)
        row = liveness(d["latents"], d["bindings"])
        row["export"] = path
        rows.append(row)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "liveness.json"), "w") as f:
        json.dump(rows, f, indent=1)
    lines = ["| export | rows | bits on (mean) | frames with 0 bits | "
             "distinct latents | self-pair units | dead |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| `%s` | %d | %.1f of %d | %.3f | %d | %.1f | %s |" % (
            r["export"], r["rows"], r["bits_on_mean"], r["bits"],
            r["zero_frames"], r["distinct_latents"],
            r["self_pair_units_mean"], "yes" if r["dead"] else "no"))
    with open(os.path.join(a.out, "liveness.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
