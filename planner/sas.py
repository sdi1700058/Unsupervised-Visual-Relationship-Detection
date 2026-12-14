"""The SAS file of a planning task, and one run of Fast Downward.

The SAS file replaces the PDDL translator, which is slow on hundreds of bits. A bit is one binary variable, with value 0 for "the bit
is 1" and value 1 for "the bit is 0", as the translator writes it. The goal
holds every bit. The exit code of Fast Downward gives the reason of a
failure (`driver/returncodes.py`).
"""

import glob
import os
import re
import subprocess
import time

from planner.pddl.planner import find_fast_downward

PLANNERS = ("blind", "lmcut", "mands", "lama_first")
# The Merge-and-Shrink search of Latplan (AMA3). Fast Downward 24.06 needs
# the parentheses after each scoring function.
# Fast Downward 24.06.0 passes these options in the wrong order (issue1173),
# so use 24.06.1 or later (planner/install_fd.sh).
MANDS = ("astar(merge_and_shrink(shrink_strategy=shrink_bisimulation(greedy=false),"
         "merge_strategy=merge_sccs(order_of_sccs=topological,"
         "merge_selector=score_based_filtering(scoring_functions="
         "[goal_relevance(),dfp(),total_order()])),"
         "label_reduction=exact(before_shrinking=true,before_merging=false),"
         "max_states=50k,threshold_before_merge=1))")
CONFIG = {"blind": ["--search", "astar(blind())"],
          "lmcut": ["--search", "astar(lmcut())"],
          "mands": ["--search", MANDS],
          "lama_first": ["--alias", "lama-first"]}
# Exit code 12: the search stopped without a plan and without a limit
# (src/search/planner.cc). A* stops so only when it expanded every
# reachable state, so no plan exists.
REASONS = {0: "found", 1: "found", 2: "found", 3: "found",
           10: "unsolvable", 11: "unsolvable", 12: "exhausted",
           20: "out_of_memory", 22: "out_of_memory",
           21: "out_of_time", 23: "out_of_time",
           24: "out_of_memory_and_time"}


def _value(bit):
    return 0 if bit else 1


def operator_block(operators):
    """The operator part of a SAS file, the same for every task of a setup.

    The AMA1 operators of KIT fill about 141 MB, so a caller makes this text
    once for each setup and passes it to `write_sas`.
    """
    lines = [str(len(operators))]
    for k, op in enumerate(operators):
        changed = set(op["add"]) | set(op["del"])
        prevail = [(b, v) for b, v in sorted(op["pre"].items())
                   if b not in changed]
        effects = []
        for bits, post in ((op["add"], 0), (op["del"], 1)):
            for b in bits:
                need = op["pre"].get(b)
                effects.append((b, -1 if need is None else _value(need), post))
        lines += ["begin_operator", "op%d" % k, str(len(prevail))]
        lines += ["%d %d" % (b, _value(v)) for b, v in prevail]
        lines.append(str(len(effects)))
        lines += ["0 %d %d %d" % e for e in sorted(effects)]
        lines += ["1", "end_operator"]
    lines.append("0")
    return "\n".join(lines) + "\n"


def write_sas(path, n_bits, operators, init, goal, block=None):
    """Write the SAS file of one task: `init` and `goal` are bit vectors.

    `block` is the text of `operator_block(operators)`, when the caller
    already has it.
    """
    lines = ["begin_version", "3", "end_version", "begin_metric", "0",
             "end_metric", str(n_bits)]
    for b in range(n_bits):
        lines += ["begin_variable", "var%d" % b, "-1", "2",
                  "Atom b%d()" % b, "NegatedAtom b%d()" % b, "end_variable"]
    lines.append("0")
    lines.append("begin_state")
    lines += [str(_value(init[b])) for b in range(n_bits)]
    lines.append("end_state")
    lines += ["begin_goal", str(n_bits)]
    lines += ["%d %d" % (b, _value(goal[b])) for b in range(n_bits)]
    lines.append("end_goal")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
        f.write(block if block is not None else operator_block(operators))


def run_planner(task_file, planner, out_dir, time_limit="10m",
                memory_limit="8G", fd=None):
    """Run one planner on a SAS file, or on `[domain, problem]` PDDL files.

    Returns `found`, `reason`, `returncode`, `seconds` (wall time),
    `search_seconds` (from the log, or None), `plan` (operator indices) and
    `cost`.
    """
    fd = fd or find_fast_downward()
    if fd is None:
        raise RuntimeError("Fast Downward is not built, see planner/install_fd.sh")
    files = list(task_file) if isinstance(task_file, (list, tuple)) else [task_file]
    # The planner runs inside out_dir, so every path must be absolute.
    files = [os.path.abspath(f) for f in files]
    out_dir = os.path.abspath(out_dir)
    plan_file = os.path.join(out_dir, "plan.txt")
    for old in glob.glob(plan_file + "*"):
        os.remove(old)
    config = CONFIG[planner]
    limits = ["--overall-time-limit", time_limit,
              "--overall-memory-limit", memory_limit, "--plan-file", plan_file]
    if config[0] == "--alias":
        cmd = [fd] + config + limits + files
    else:
        cmd = [fd] + limits + files + config
    start = time.time()
    proc = subprocess.run(cmd, cwd=out_dir, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True)
    seconds = time.time() - start
    with open(os.path.join(out_dir, "planner.log"), "w") as f:
        f.write(proc.stdout)
    # An anytime planner writes plan.txt.1, plan.txt.2 and so on, and the
    # last plan is the best one. Sort by the number, not by the text.
    found_files = sorted(glob.glob(plan_file + "*"),
                         key=lambda p: int(p.rsplit(".", 1)[1])
                         if p.rsplit(".", 1)[1].isdigit() else 0)
    plan, cost = [], None
    if found_files:
        with open(found_files[-1]) as f:
            for line in f:
                line = line.strip()
                op_match = re.match(r"\((?:op|act_)(\d+)\s*\)", line)
                if op_match:
                    plan.append(int(op_match.group(1)))
                cost_match = re.search(r"cost = (\d+)", line)
                if cost_match:
                    cost = int(cost_match.group(1))
    search = re.findall(r"Search time: ([0-9.]+)s", proc.stdout)
    found = bool(found_files) and proc.returncode in (0, 1, 2, 3)
    reason = REASONS.get(proc.returncode, "error_%d" % proc.returncode)
    if reason == "found" and not found:
        reason = "error_%d" % proc.returncode
    return {"found": found,
            "reason": reason, "returncode": int(proc.returncode),
            "seconds": seconds,
            "search_seconds": float(search[-1]) if search else None,
            "plan": plan, "cost": cost}
