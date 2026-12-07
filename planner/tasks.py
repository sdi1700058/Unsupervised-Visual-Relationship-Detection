"""The planning tasks: a start frame and a goal frame of one clip.

A task is (clip, i, j) with i < j (spec section 4). The general rule takes
j = i + k for each k in `KS`, where the two frames have different latents.
The special rules take the pairs that the labels or the true relations give.
Each rule and each k keeps at most `PER_RULE` tasks, drawn with a seed.
A task file holds the tasks of one dataset, and every source reads it. Its
general tasks need different ground-truth latents (the oracle export), so
that the truth changes in each task. S5 and S6 on
HA-ViD and KIT need whole-take files that do not exist, so this module does
not make them::

    .venv-local/bin/python -m planner.tasks --dataset se --export E.npz \
        --run RUN_DIR --oracle ORACLE.npz --out tasks_se.json [--seed 0] \
        [--clips test|testval|val]

With `--clips val`, the tasks come from the validation clips only. Use them
for a grid search and for the choice of a parameter. The default `test` gives
the tasks of the final table. Every clip set follows the same rules.
"""

import json

import numpy as np

from metrics.sources import CLIP_SPLITS, clip_of, frame_of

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
    frames have rows and, when `latents` is not None, different latents."""
    rows = clip_rows(frame_ids)
    z = None if latents is None else np.asarray(latents)
    out = {}
    for k in ks:
        found = []
        for clip in clips:
            fr = rows.get(clip, {})
            for i in sorted(fr):
                j = i + k
                if j in fr and (z is None or (z[fr[i]] != z[fr[j]]).any()):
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
    box."""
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
    """Task S4 or S8.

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


def write_task_file(path, by_rule, **meta):
    """Write the tasks `{name: [task]}` as (clip, i, j), with `meta`."""
    doc = dict(meta, tasks=dict(
        (name, [{"clip": t["clip"], "i": t["i"], "j": t["j"]} for t in ts])
        for name, ts in by_rule.items()))
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)


def read_task_file(path, frame_ids, dataset=None):
    """`{name: [task]}` of a task file, with the rows of `frame_ids`.

    It stops on a task file of another `dataset`, on a task with i >= j and
    on a task whose rows are not in frame order.
    """
    with open(path) as f:
        doc = json.load(f)
    if dataset is not None and doc.get("dataset") not in (None, dataset):
        raise SystemExit("%s holds the tasks of %s, not of %s"
                         % (path, doc.get("dataset"), dataset))
    rows = clip_rows(frame_ids)
    out = {}
    for name, ts in doc["tasks"].items():
        out[name] = []
        for t in ts:
            fr = rows.get(t["clip"], {})
            if t["i"] not in fr or t["j"] not in fr:
                raise SystemExit("%s: no row for %s frames %d and %d"
                                 % (path, t["clip"], t["i"], t["j"]))
            if not t["i"] < t["j"] or not fr[t["i"]] < fr[t["j"]]:
                raise SystemExit("%s: %s frames %d and %d are not in order"
                                 % (path, t["clip"], t["i"], t["j"]))
            out[name].append(_task(name, t["clip"], t["i"], t["j"], fr))
    return out


def task_file_clips(path):
    """The clip set of a task file: test, testval or val. A file with no
    `clips` key holds test tasks."""
    with open(path) as f:
        return json.load(f).get("clips", "test")


def main(argv=None):
    import argparse
    import os
    from metrics.action_labels import labels_for
    from metrics.sources import clip_of, read_split, row_split
    from metrics.triplet_eval import dataset_spec
    ap = argparse.ArgumentParser(description="write the task file of a dataset")
    ap.add_argument("--dataset", required=True,
                    choices=("se", "havid", "kit", "vidvrd"))
    ap.add_argument("--export", required=True, help="an export, for its frames")
    ap.add_argument("--oracle", required=True,
                    help="the oracle export: general tasks need its latents to differ")
    ap.add_argument("--run", required=True, help="the run, for its split")
    ap.add_argument("--truth", help="a truth folder instead of the default")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-rule", type=int, default=PER_RULE)
    ap.add_argument("--clips", default="test", choices=sorted(CLIP_SPLITS),
                    help="the clips of the tasks: test, test and val, or val "
                    "only (the clips for a grid search and a choice)")
    a = ap.parse_args(argv)
    frame_ids = [str(f) for f in np.load(a.export)["frame_ids"]]
    oracle = np.load(a.oracle)
    if [str(f) for f in oracle["frame_ids"]] != frame_ids:
        raise SystemExit("the oracle export has other frames than the export")
    split = row_split(frame_ids, read_split(a.run))
    keep = CLIP_SPLITS[a.clips]
    clips = sorted(set(clip_of(f) for f, s in zip(frame_ids, split) if s in keep))
    truth = dataset_spec(a.dataset, export=a.export, run=a.run,
                         truth=a.truth)["truth"]
    docs = {}
    for clip in sorted(set(clip_of(f) for f in frame_ids)):
        with open(os.path.join(truth, clip + ".json")) as f:
            docs[clip] = json.load(f)
    labels = labels_for(a.dataset, frame_ids) if a.dataset == "kit" else None
    labels_aa = (labels_for("havid", frame_ids, level="aa")
                 if a.dataset == "havid" else None)
    by_rule = all_tasks(a.dataset, frame_ids, oracle["latents"], labels,
                        labels_aa, docs, clips, seed=a.seed, per_rule=a.per_rule)
    write_task_file(a.out, by_rule, dataset=a.dataset, seed=a.seed,
                    per_rule=a.per_rule, clips=a.clips, export=a.export,
                    run=a.run, oracle=a.oracle,
                    general="different oracle latents")
    print("wrote %s: %s" % (a.out, ", ".join(
        "%s %d" % (n, len(v)) for n, v in sorted(by_rule.items()))))


if __name__ == "__main__":
    main()
