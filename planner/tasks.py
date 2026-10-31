"""The planning tasks of plan validity: two frames of one test clip.

Spec section 4 and THESIS-MODEL section A'. A task is (clip, i, j) with
i < j. The general rule takes j = i + k for each k in `KS`, where the two
frames have different latents. The special rules take the pairs that the
labels or the true relations give. Each rule and each k keeps at most
`PER_RULE` tasks, drawn with a seed. S5 and S6 on HA-ViD and KIT need
whole-take files that do not exist, so this module does not make them.

numpy and the standard library, Python 3.6.
"""

import numpy as np

from metrics.sources import clip_of, frame_of

KS = (2, 4, 7, 14)
PER_RULE = 20


def clip_rows(frame_ids):
    """`{clip: {frame: row}}` of the rows of an export."""
    out = {}
    for row, fid in enumerate(frame_ids):
        out.setdefault(clip_of(fid), {})[frame_of(fid)] = row
    return out


def _task(rule, clip, i, j, rows):
    return {"rule": rule, "clip": clip, "i": int(i), "j": int(j),
            "k": int(j - i), "row_i": int(rows[i]), "row_j": int(rows[j])}


def general_tasks(frame_ids, latents, clips, ks=KS):
    """`{k: [task]}`: each pair (i, i + k) of a clip in `clips` whose two
    frames have rows and different latents."""
    rows = clip_rows(frame_ids)
    z = np.asarray(latents)
    out = {}
    for k in ks:
        found = []
        for clip in clips:
            fr = rows.get(clip, {})
            for i in sorted(fr):
                j = i + k
                if j in fr and (z[fr[i]] != z[fr[j]]).any():
                    found.append(_task("general", clip, i, j, fr))
        out[k] = found
    return out


def segment_tasks(rule, frame_ids, labels, clips):
    """One task for each run of one label in a clip, from its first frame to
    its last frame. A run of one frame and an empty label give no task."""
    rows = clip_rows(frame_ids)
    out = []
    for clip in clips:
        fr = rows.get(clip, {})
        frames = sorted(fr)
        start = 0
        for n in range(1, len(frames) + 1):
            if (n == len(frames)
                    or labels[fr[frames[n]]] != labels[fr[frames[start]]]):
                if (labels[fr[frames[start]]] != ""
                        and frames[n - 1] > frames[start]):
                    out.append(_task(rule, clip, frames[start],
                                     frames[n - 1], fr))
                start = n
    return out


def whole_clip_tasks(rule, frame_ids, clips):
    """One task for each clip, from its first frame to its last frame."""
    rows = clip_rows(frame_ids)
    out = []
    for clip in clips:
        fr = rows.get(clip, {})
        if len(fr) >= 2:
            out.append(_task(rule, clip, min(fr), max(fr), fr))
    return out


def anchor_tasks(rule, frame_ids, docs, clips):
    """S1: the first and the last frame where each object of the clip has a
    box (THESIS-MODEL A'.2)."""
    rows = clip_rows(frame_ids)
    out = []
    for clip in clips:
        doc, fr = docs[clip], rows.get(clip, {})
        tids = set(o["tid"] for o in doc.get("subject/objects", []))
        full = [t for t, objs in enumerate(doc.get("trajectories", []))
                if tids and tids <= set(o["tid"] for o in objs) and t in fr]
        if len(full) >= 2 and full[-1] > full[0]:
            out.append(_task(rule, clip, full[0], full[-1], fr))
    return out


def relation_tasks(rule, frame_ids, docs, clips, segment=False):
    """S4 or S8 of THESIS-MODEL A'.2.

    S4 (`segment=False`) pairs two boundary frames of the true relations
    whose true relation sets differ. S8 (`segment=True`) takes the first and
    the last frame of each relation instance.
    """
    rows = clip_rows(frame_ids)
    out = []
    for clip in clips:
        fr = rows.get(clip, {})
        insts = docs[clip].get("relation_instances", [])
        if segment:
            for r in insts:
                i, j = int(r["begin_fid"]), int(r["end_fid"]) - 1
                if i in fr and j in fr and j > i:
                    out.append(_task(rule, clip, i, j, fr))
            continue

        def truth(t):
            return frozenset((r["predicate"], r["subject_tid"], r["object_tid"])
                             for r in insts
                             if r["begin_fid"] <= t < r["end_fid"])

        bounds = sorted(set(t for r in insts
                            for t in (int(r["begin_fid"]),
                                      int(r["end_fid"]) - 1)
                            if t in fr))
        for a in range(len(bounds)):
            for b in range(a + 1, len(bounds)):
                i, j = bounds[a], bounds[b]
                if truth(i) != truth(j):
                    out.append(_task(rule, clip, i, j, fr))
    return out


def all_tasks(dataset, frame_ids, latents, labels, labels_aa, docs, clips,
              seed=0, per_rule=PER_RULE, ks=KS):
    """`{name: [task]}` of one dataset, at most `per_rule` tasks each.

    `labels` are the action labels of each row (KIT), `labels_aa` the atomic
    actions of HA-ViD. Either may be None.
    """
    found = {}
    for k, ts in general_tasks(frame_ids, latents, clips, ks).items():
        found["general_k%d" % k] = ts
    if dataset == "se":
        found["S1_action"] = anchor_tasks("S1_action", frame_ids, docs, clips)
    if dataset == "havid":
        found["S2_action"] = whole_clip_tasks("S2_action", frame_ids, clips)
        if labels_aa is not None:
            found["S7_atomic"] = segment_tasks("S7_atomic", frame_ids,
                                               labels_aa, clips)
    if dataset == "kit":
        found["S3_action"] = whole_clip_tasks("S3_action", frame_ids, clips)
        if labels is not None:
            found["S7_atomic"] = segment_tasks("S7_atomic", frame_ids,
                                               labels, clips)
    if dataset in ("se", "vidvrd"):
        found["S6_whole_clip"] = whole_clip_tasks("S6_whole_clip",
                                                  frame_ids, clips)
    found["S4_relation"] = relation_tasks("S4_relation", frame_ids, docs,
                                          clips)
    if dataset == "vidvrd":
        found["S8_relation_segment"] = relation_tasks(
            "S8_relation_segment", frame_ids, docs, clips, segment=True)
    rng = np.random.RandomState(seed)
    out = {}
    for name in sorted(found):
        ts = found[name]
        if len(ts) > per_rule:
            pick = sorted(rng.choice(len(ts), per_rule, replace=False))
            ts = [ts[p] for p in pick]
        out[name] = ts
    return out
