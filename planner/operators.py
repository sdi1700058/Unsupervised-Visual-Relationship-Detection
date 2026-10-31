"""The operators of plan validity, mined from the transitions of an export.

Spec section 4. Two operator types, each from all clips or from the train
clips only:

- weakest precondition: one operator for each distinct effect. Its
  precondition holds only the bits that the effect changes, as
  `planner/pddl/planner.py` writes them.
- AMA1 (Asai and Fukunaga 2018, the setup of the FOSAE paper): one operator
  for each distinct transition. Its precondition is the full previous state.

numpy and the standard library, Python 3.6.
"""

import numpy as np

from metrics.sources import clip_transitions

SETUPS = ("weakest_train", "weakest_all", "ama1_train", "ama1_all")


def transitions(latents, frame_ids, split=None, keep=("train",)):
    """`(pre, suc)`: the latents of neighbouring frames of one clip.

    With `split`, only the transitions whose first row has a split in
    `keep` stay.
    """
    pre, suc = clip_transitions(frame_ids)
    if split is not None and len(pre):
        ok = np.isin(np.asarray(split)[pre], keep)
        pre, suc = pre[ok], suc[ok]
    z = np.asarray(latents).astype(np.int8)
    return z[pre], z[suc]


def weakest_operators(pre, suc):
    """One operator for each distinct (add, delete) effect.

    A transition that changes no bit gives no operator.
    """
    add = (pre == 0) & (suc == 1)
    dele = (pre == 1) & (suc == 0)
    keep = (add | dele).any(axis=1)
    if not keep.any():
        return []
    key = np.concatenate([add[keep], dele[keep]], axis=1).astype(np.int8)
    uniq, counts = np.unique(key, axis=0, return_counts=True)
    width = pre.shape[1]
    out = []
    for row, n in zip(uniq, counts):
        a = np.nonzero(row[:width])[0]
        d = np.nonzero(row[width:])[0]
        cond = dict([(int(b), 0) for b in a] + [(int(b), 1) for b in d])
        out.append({"pre": cond, "add": [int(b) for b in a],
                    "del": [int(b) for b in d], "count": int(n)})
    return out


def ama1_operators(pre, suc):
    """One operator for each distinct (previous state, next state) pair that
    changes a bit. Its precondition is the full previous state."""
    changed = (pre != suc).any(axis=1)
    if not changed.any():
        return []
    key = np.concatenate([pre[changed], suc[changed]], axis=1).astype(np.int8)
    uniq, counts = np.unique(key, axis=0, return_counts=True)
    width = pre.shape[1]
    out = []
    for row, n in zip(uniq, counts):
        s0, s1 = row[:width], row[width:]
        out.append({"pre": dict((int(b), int(s0[b])) for b in range(width)),
                    "add": [int(b) for b in np.nonzero((s0 == 0) & (s1 == 1))[0]],
                    "del": [int(b) for b in np.nonzero((s0 == 1) & (s1 == 0))[0]],
                    "count": int(n)})
    return out


def operators_for(setup, latents, frame_ids, split):
    """The operators of one setup of `SETUPS`."""
    if setup not in SETUPS:
        raise ValueError("setup %r is not one of %r" % (setup, SETUPS))
    kind, scope = setup.split("_")
    pre, suc = transitions(latents, frame_ids,
                           split if scope == "train" else None)
    if kind == "weakest":
        return weakest_operators(pre, suc)
    return ama1_operators(pre, suc)
