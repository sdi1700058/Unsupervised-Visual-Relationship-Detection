#!/usr/bin/env python3
"""Link the VidVRD train clips and the official test clips into one folder.

One bake then holds both, so the training scores its test BCE on the official
test clips. The same bake gives one export that holds every clip the
evaluation reads. The links are relative, and the source files stay where
they are.

    python3 tools/datasets/make_vidvrd_official.py \\
        --train workbench/scripts/train/rung_ids/vidvrd-fresh.txt \\
        --test workbench/scripts/train/rung_ids/vidvrd-official-test124.txt \\
        --ids-out workbench/scripts/train/rung_ids/vidvrd-official269.txt

Standard library only, Python 3.6.
"""

import argparse
import os

ROOT_DEFAULT = "data/video/vidvrd"


def _read(path):
    with open(path) as f:
        return [line.strip() for line in f
                if line.strip() and not line.lstrip().startswith("#")]


def _link(src, dst):
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.relpath(src, os.path.dirname(dst)), dst)


def link_clips(root, out, train_ids, test_ids):
    """Link the annotation and the frame folder of each clip into `out`.

    Returns the number of clips linked. A clip with no annotation or no
    frames stops the tool.
    """
    os.makedirs(os.path.join(out, "annotations"), exist_ok=True)
    os.makedirs(os.path.join(out, "frames_30fps"), exist_ok=True)
    n = 0
    for part, ids in (("train", train_ids), ("test", test_ids)):
        for clip in ids:
            _link(os.path.join(root, "annotations", part, clip + ".json"),
                  os.path.join(out, "annotations", clip + ".json"))
            _link(os.path.join(root, "frames_30fps", part, clip),
                  os.path.join(out, "frames_30fps", clip))
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--out", default=os.path.join(ROOT_DEFAULT, "official"))
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--ids-out", required=True)
    a = ap.parse_args(argv)
    train, test = _read(a.train), _read(a.test)
    n = link_clips(a.root, a.out, train, test)
    with open(a.ids_out, "w") as f:
        f.write("".join(c + "\n" for c in train + test))
    print("linked %d clips into %s, wrote %s" % (n, a.out, a.ids_out))


if __name__ == "__main__":
    main()
