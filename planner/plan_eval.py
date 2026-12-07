#!/usr/bin/env python3
"""The planning runs of one source of one dataset: is a plan found?

For each task (`planner/tasks.py`), operator setup (`planner/operators.py`)
and planner (`planner/sas.py`), it records whether Fast Downward found a plan,
the reason of a failure, the times, the plan length, the real latent changes
and the memorisation shares. This is the "found" of Latplan found/valid/optimal.
The plan traces go to an npz file, which `planner/plan_check.py` checks::

    .venv-local/bin/python planner/plan_eval.py --dataset se --export E.npz \\
        --run RUN_DIR --out DIR [--source learned|random|R1|R2|oracle] [--seed 0] \\
        [--oracle ORACLE.npz] [--setups ...] [--planners ...] \\
        [--time-limit 10m] [--memory-limit 8G] [--per-rule 20] [--tasks FILE] \\
        [--clips test|testval|val]

With `--tasks`, the tasks come from a task file (`planner/tasks.py`), the
same for every source. With `--clips val`, the tasks come from the validation
clips only, and the file stem ends in `_val`. Use val for a grid search and
for the choice of a parameter. A task file made with `--clips val` needs
`--clips val`, and a task file of another clip set cannot go with `--clips val`.
The setups of the scope all learn from the test transitions too. So with
`--clips val`, the default `--setups` is the two train setups, and a setup of
the scope all stops the run.
"""

import argparse
import json
import os

import numpy as np

from metrics.sources import CLIP_SPLITS, GT_SOURCES, clip_of, \
    load_oracle_source, load_source, read_split, row_split
from planner import operators, sas, tasks
from planner.pddl.planner import replay


def stop_on_test_leak(task_splits, setups):
    """Stop when val tasks meet a setup that learns from the test clips.

    A setup of the scope all (`weakest_all`, `ama1_all`) mines its operators
    from every transition, the test transitions too. A grid search and the
    choice of a parameter use the validation clips, so they need the setups
    that learn from the train clips only.
    """
    if tuple(task_splits) != ("val",):
        return
    leaky = [x for x in setups if x.split("_")[-1] != "train"]
    if leaky:
        raise SystemExit(
            "the clip set val needs setups that learn from the train clips "
            "only, but %s learn from all clips, the test clips too. Use "
            "weakest_train or ama1_train." % ", ".join(leaky))


def plan_task(z, task, ops, planner, out_dir, time_limit, memory_limit,
              block=None):
    """One planner run on one task. A start equal to the goal needs no run.

    `block` is the operator text of the setup, made once.
    """
    start, goal = z[task["row_i"]], z[task["row_j"]]
    if (start == goal).all():
        return {"found": True, "reason": "start_is_goal", "returncode": None,
                "seconds": 0.0, "search_seconds": 0.0, "plan": [], "cost": 0}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "task.sas")
    sas.write_sas(path, z.shape[1], ops, start, goal, block=block)
    result = sas.run_planner(path, planner, out_dir, time_limit, memory_limit)
    os.remove(path)  # one SAS file can take 100 MB, and the plan is kept
    return result


def memorisation(trace, train_states, train_steps):
    """The shares of the plan states (after the start) and of the plan steps
    that occur in the train clips (Cube-Space AE, figure 5).
    """
    states = [s.tobytes() for s in trace[1:]]
    steps = [(trace[n].tobytes(), trace[n + 1].tobytes())
             for n in range(len(trace) - 1)]
    if not steps:
        return {"states": None, "steps": None}
    return {"states": sum(s in train_states for s in states) / float(len(states)),
            "steps": sum(s in train_steps for s in steps) / float(len(steps))}


def real_changes(z, task):
    """The number of neighbouring rows of the real window whose latents differ."""
    window = z[task["row_i"]:task["row_j"] + 1]
    return int((window[1:] != window[:-1]).any(axis=1).sum())


def run(dataset, latents, frame_ids, split, docs, labels, labels_aa, setups,
        planners, out_dir, time_limit, memory_limit, per_rule=tasks.PER_RULE,
        seed=0, ks=tasks.KS, task_splits=("test",), rules=None,
        task_file=None, source="learned"):
    """Every task, setup and planner of one source. Returns the records.

    The tasks come from `task_file`, or else from the clips whose split is in
    `task_splits`. `rules` keeps only the named rules. Each record carries
    `source` and `seed`, so that records of several sources can be told apart.
    """
    z = np.asarray(latents).astype(np.int8)
    if task_file:
        by_rule = tasks.read_task_file(task_file, frame_ids, dataset)
        task_splits = CLIP_SPLITS[tasks.task_file_clips(task_file)]
    else:
        test_clips = sorted(set(clip_of(f) for f, s in zip(frame_ids, split)
                                if s in task_splits))
        by_rule = tasks.all_tasks(dataset, frame_ids, z, labels, labels_aa,
                                  docs, test_clips, seed=seed,
                                  per_rule=per_rule, ks=ks)
    stop_on_test_leak(task_splits, setups)
    if rules:
        unknown = sorted(set(rules) - set(by_rule))
        if unknown:
            raise SystemExit("%s has no rule %s" % (dataset, ", ".join(unknown)))
        by_rule = dict((n, v) for n, v in by_rule.items() if n in rules)
    pre, suc = operators.transitions(z, frame_ids, split)
    train_states = set(s.tobytes() for s in np.vstack([pre, suc]))
    train_steps = set((a.tobytes(), b.tobytes()) for a, b in zip(pre, suc))
    records, traces = [], {}
    for setup in setups:
        ops = operators.operators_for(setup, z, frame_ids, split)
        block = sas.operator_block(ops)
        for name in sorted(by_rule):
            for t, task in enumerate(by_rule[name]):
                for planner in planners:
                    where = os.path.join(out_dir, "work", setup, name,
                                         "%03d" % t, planner)
                    r = plan_task(z, task, ops, planner, where, time_limit,
                                  memory_limit, block=block)
                    trace = (replay(z[task["row_i"]], ops, r["plan"])
                             if r["found"] else z[task["row_i"]][None, :])
                    key = str(len(records))
                    traces[key] = trace
                    records.append(dict(task, rule=name, setup=setup,
                                        planner=planner, source=source,
                                        seed=seed, n_operators=len(ops),
                                        found=r["found"], reason=r["reason"],
                                        returncode=r["returncode"],
                                        seconds=r["seconds"],
                                        search_seconds=r["search_seconds"],
                                        cost=r["cost"],
                                        plan_length=len(r["plan"]),
                                        real_changes=real_changes(z, task),
                                        memorisation=memorisation(
                                            trace, train_states, train_steps),
                                        trace=key))
    return {"dataset": dataset, "task_splits": list(task_splits),
            "task_file": task_file, "source": source, "seed": seed,
            "setups": list(setups),
            "planners": list(planners), "time_limit": time_limit,
            "memory_limit": memory_limit,
            "tasks": dict((n, len(v)) for n, v in by_rule.items()),
            "records": records, "traces": traces}


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def table(result):
    """The found share by rule, setup and planner, and the FOSAE paper setup."""
    rows = {}
    for r in result["records"]:
        rows.setdefault((r["rule"], r["setup"], r["planner"]), []).append(r)
    out = ["| rule | setup | planner | tasks | found (start is goal apart) | start is goal | "
           "mean seconds | mean plan length | mean real changes | "
           "memorised states |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(rows):
        rs = rows[key]
        out.append("| %s | %s | %s | %d | %.2f | %d | %s | %s | %s | %s |" % (
            key[0], key[1], key[2], len(rs),
            np.mean([x["found"] and x["reason"] != "start_is_goal" for x in rs]),
            sum(x["reason"] == "start_is_goal" for x in rs),
            "%.2f" % _mean([x["seconds"] for x in rs]),
            "%.2f" % _mean([x["plan_length"] for x in rs if x["found"]] or [0]),
            "%.2f" % _mean([x["real_changes"] for x in rs]),
            "-" if _mean([x["memorisation"]["states"] for x in rs]) is None
            else "%.2f" % _mean([x["memorisation"]["states"] for x in rs])))
    paper = [r for r in result["records"]
             if r["setup"] == "ama1_all" and r["planner"] == "blind"]
    # A start equal to its goal counts as not solved, as in the table.
    solved = [r for r in paper if r["found"] and r["reason"] != "start_is_goal"]
    out.append("")
    out.append("FOSAE paper setup (AMA1 from all transitions, blind search): "
               "%d of %d solved, %d start is goal, mean search time %s s, "
               "mean plan cost %s." % (
                   len(solved), len(paper),
                   sum(r["reason"] == "start_is_goal" for r in paper),
                   _mean([r["search_seconds"] for r in solved]),
                   _mean([r["cost"] for r in solved])))
    reasons = {}
    for r in result["records"]:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    out.append("Reasons: " + ", ".join("%s %d" % kv for kv in sorted(reasons.items())))
    return "\n".join(out) + "\n"


def main(argv=None):
    from metrics.action_labels import labels_for
    from metrics.triplet_eval import dataset_spec
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True,
                    choices=("se", "havid", "kit", "vidvrd"))
    ap.add_argument("--export", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--truth", help="a truth folder instead of the default")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="learned",
                    choices=("learned", "random", "R1", "R2", "oracle") + GT_SOURCES)
    ap.add_argument("--oracle", help="the oracle export, for --source oracle, "
                    "gt_values or gt_objects")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--setups", nargs="+",
                    help="the operator setups. The default is the four "
                    "setups, and for --clips val the two train setups")
    ap.add_argument("--planners", nargs="+", default=list(sas.PLANNERS))
    ap.add_argument("--time-limit", default="10m")
    ap.add_argument("--memory-limit", default="8G")
    ap.add_argument("--per-rule", type=int, default=tasks.PER_RULE)
    ap.add_argument("--rules", nargs="+", help="only these rules of the tasks")
    ap.add_argument("--clips", default="test", choices=sorted(CLIP_SPLITS),
                    help="the clips of the tasks: test, test and val, or val "
                    "only (for a grid search and a choice)")
    ap.add_argument("--tasks", help="a task file, the same for every source")
    a = ap.parse_args(argv)
    if a.setups is None:
        a.setups = [x for x in operators.SETUPS
                    if a.clips != "val" or x.endswith("_train")]
    stop_on_test_leak(CLIP_SPLITS[a.clips], a.setups)
    if a.tasks:
        made = tasks.task_file_clips(a.tasks)
        # An old pair (a test file with testval, or the reverse) keeps its
        # behavior. Only the clip set val must match its task file.
        if "val" in (made, a.clips) and made != a.clips:
            raise SystemExit("the task file %s holds the clip set %s, but "
                             "--clips is %s" % (a.tasks, made, a.clips))
    if a.source == "oracle":
        src = dict(np.load(a.oracle))
        src["frame_ids"] = [str(f) for f in src["frame_ids"]]
    elif a.source in GT_SOURCES:
        src = load_oracle_source(a.oracle, a.source, a.seed)
    else:
        src = load_source(a.export, a.source, a.seed)
    frame_ids = [str(f) for f in src["frame_ids"]]
    split = row_split(frame_ids, read_split(a.run))
    truth = dataset_spec(a.dataset, export=a.export, run=a.run,
                         truth=a.truth)["truth"]
    docs = {}
    for clip in sorted(set(clip_of(f) for f in frame_ids)):
        with open(os.path.join(truth, clip + ".json")) as f:
            docs[clip] = json.load(f)
    labels = labels_for(a.dataset, frame_ids) if a.dataset == "kit" else None
    labels_aa = (labels_for("havid", frame_ids, level="aa")
                 if a.dataset == "havid" else None)
    result = run(a.dataset, src["latents"], frame_ids, split, docs, labels,
                 labels_aa, a.setups, a.planners, a.out, a.time_limit,
                 a.memory_limit, per_rule=a.per_rule, seed=a.seed,
                 task_splits=CLIP_SPLITS[a.clips],
                 rules=a.rules, task_file=a.tasks, source=a.source)
    stem = os.path.join(a.out, "plans_%s_%s%s_%s" % (
        a.dataset, a.source, "" if a.source in ("learned", "oracle")
        else "_seed%d" % a.seed, a.clips))
    np.savez_compressed(stem + "_traces.npz", **result.pop("traces"))
    with open(stem + ".json", "w") as f:
        json.dump(result, f, indent=1)
    with open(stem + ".md", "w") as f:
        f.write(table(result))
    print("wrote %s.json, %d records" % (stem, len(result["records"])))


if __name__ == "__main__":
    main()
