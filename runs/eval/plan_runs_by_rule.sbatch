#!/usr/bin/env bash
# The planning runs of one dataset, setup and planner, with one array task
# for each source and rule. Use it for long planner limits, where one array
# task of plan_runs.sbatch would take too long.
#
#   sbatch --array=0-9 --export=ALL,DS=se,OUT=workbench/eval/pipeline/<date>,PLANS=plans_10m,RULES="S1_action general_k2" \
#          runs/eval/plan_runs_by_rule.sbatch
#
# Sources: rep1, rep2, rep3, oracle, random (seed 0) by default, or the
# list in SOURCES_LIST. randomN is the random source with seed N, and random
# is seed 0. gt_valuesN and gt_objectsN are the two ground-truth random
# sources with seed N (no N means seed 0): the same export, run and oracle
# export as the oracle line, so these also have no decoder. Task i takes
# source i / (number of rules) and rule i % (number of rules). The array is
# 0 to (number of sources) x (number of rules) - 1.
# Inputs: DS, OUT and RULES. Optional: PLANS (default plans_10m), SETUP
# (default weakest_train), PLANNER (default blind), TIME_LIMIT (default 10m),
# MEMORY_LIMIT (default 8G), SOURCES_LIST, PER_RULE, TASKS (a task file of planner/tasks.py,
# the same tasks for every source), CLIPS (test, testval or val, default test).
# CLIPS=val plans the validation clips only, and the plan files end in _val.
# Use it for a grid search and for the choice of a parameter. Two rules
# protect the choice of a parameter:
# - CLIPS=val needs a train setup. SETUP must be weakest_train or ama1_train,
#   because weakest_all and ama1_all learn their operators from every
#   transition, the test transitions too. The job stops with exit code 2
#   otherwise.
# - CLIPS other than test needs PLANS, a folder of its own, for example
#   PLANS=plans_val_10m. A test run and a val run in one folder share the work
#   files of the planner, and parallel jobs delete the files of each other.
#   The job stops with exit code 2 when PLANS is not set.
# A TASKS file made with --clips val needs CLIPS=val. Run evaluate.sbatch
# first for runs.txt and the oracle source.
#SBATCH --job-name=plan-rule
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f planner/plan_eval.py ]] || { echo "FATAL: submit from the public root" >&2; exit 2; }
[[ -n "${DS:-}" && -n "${OUT:-}" && -n "${RULES:-}" ]] || { echo "FATAL: set DS, OUT and RULES" >&2; exit 2; }
export TMPDIR="${PWD}/.claude/tmp" PYTHONDONTWRITEBYTECODE=1
OUT="${OUT}/${DS}"
read -r -a SOURCES <<< "${SOURCES_LIST:-rep1 rep2 rep3 oracle random}"
read -r -a RULE_LIST <<< "${RULES}"
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
source="${SOURCES[$((i / ${#RULE_LIST[@]}))]}"
rule="${RULE_LIST[$((i % ${#RULE_LIST[@]}))]}"
setup="${SETUP:-weakest_train}"
planner="${PLANNER:-blind}"
clips="${CLIPS:-test}"
case "${clips}" in
    test|testval|val) ;;
    *) echo "FATAL: CLIPS is ${clips}, use test, testval or val" >&2; exit 2 ;;
esac
if [[ "${clips}" != test && -z "${PLANS:-}" ]]; then
    echo "FATAL: CLIPS is ${clips}, so set PLANS to a folder of its own, e.g. plans_val_10m (a test run and a ${clips} run must not share work files)" >&2
    exit 2
fi
if [[ "${clips}" == val && "${setup}" != *_train ]]; then
    echo "FATAL: CLIPS is val, so SETUP must be weakest_train or ama1_train, not ${setup} (the setups of the scope all learn from the test clips)" >&2
    exit 2
fi

mapfile -t RUNS < "${OUT}/runs.txt"
args=(--dataset "${DS}" --setups "${setup}" --planners "${planner}" --rules "${rule}"
      --time-limit "${TIME_LIMIT:-10m}" --memory-limit "${MEMORY_LIMIT:-8G}"
      --clips "${clips}"
      --out "${OUT}/${PLANS:-plans_10m}/${source}/${setup}_${planner}_${rule}")
[[ -n "${PER_RULE:-}" ]] && args+=(--per-rule "${PER_RULE}")
[[ -n "${TASKS:-}" ]] && args+=(--tasks "${TASKS}")
case "${source}" in
    rep*) run="${RUNS[$((${source#rep} - 1))]}"
          args+=(--export "${run}/planner_export.npz" --run "${run}") ;;
    oracle) args+=(--export "${RUNS[0]}/planner_export.npz" --run "${RUNS[0]}"
                   --source oracle --oracle "${OUT}/sources/oracle.npz") ;;
    random*) seed="${source#random}"
             args+=(--export "${RUNS[0]}/planner_export.npz" --run "${RUNS[0]}"
                    --source random --seed "${seed:-0}") ;;
    gt_values*) seed="${source#gt_values}"
                args+=(--export "${RUNS[0]}/planner_export.npz" --run "${RUNS[0]}"
                       --source gt_values --seed "${seed:-0}"
                       --oracle "${OUT}/sources/oracle.npz") ;;
    gt_objects*) seed="${source#gt_objects}"
                 args+=(--export "${RUNS[0]}/planner_export.npz" --run "${RUNS[0]}"
                        --source gt_objects --seed "${seed:-0}"
                        --oracle "${OUT}/sources/oracle.npz") ;;
esac
echo "== ${DS} ${source} ${setup} ${planner} ${rule} $(date +%T)"
.venv-local/bin/python planner/plan_eval.py "${args[@]}"
echo "== done $(date +%T)"
