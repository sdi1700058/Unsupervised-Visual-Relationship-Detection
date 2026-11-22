#!/usr/bin/env bash
# The planning runs of one dataset, one array task for each source, setup
# and planner. Run runs/eval/evaluate.sbatch first: it writes the runs list
# and the oracle source.
#
#   sbatch --array=0-39 --export=ALL,DS=se,OUT=workbench/eval/pipeline/2026-11-01 \
#          runs/eval/plan_runs.sbatch
#
# Sources: rep1, rep2, rep3 (output), oracle (ground truth), random (seed 0).
# Setups: the four of planner/operators.py. Planners: blind and lama_first.
# 5 sources x 4 setups x 2 planners = 40 tasks, numbered 0 to 39.
#
# Inputs: DS, OUT (as in evaluate.sbatch), and optional TIME_LIMIT,
# MEMORY_LIMIT and PER_RULE for each planner call. Optional TASKS: a task file
# of planner/tasks.py, the same tasks for every source. Without it, the general
# tasks of each source depend on its own latents (planner/tasks.py).
#SBATCH --job-name=plan-runs
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f planner/plan_eval.py ]] || { echo "FATAL: submit from the public root" >&2; exit 2; }
[[ -n "${DS:-}" && -n "${OUT:-}" ]] || { echo "FATAL: set DS and OUT" >&2; exit 2; }
export TMPDIR="${PWD}/.claude/tmp" PYTHONDONTWRITEBYTECODE=1
OUT="${OUT}/${DS}"
SOURCES=(rep1 rep2 rep3 oracle random)
SETUPS=(ama1_all ama1_train weakest_all weakest_train)
PLANNERS=(blind lama_first)
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
source="${SOURCES[$((i / 8))]}"
setup="${SETUPS[$(((i / 2) % 4))]}"
planner="${PLANNERS[$((i % 2))]}"

mapfile -t RUNS < "${OUT}/runs.txt"
args=(--dataset "${DS}" --setups "${setup}" --planners "${planner}"
      --time-limit "${TIME_LIMIT:-60s}" --memory-limit "${MEMORY_LIMIT:-4G}"
      --out "${OUT}/plans/${source}/${setup}_${planner}")
[[ -n "${PER_RULE:-}" ]] && args+=(--per-rule "${PER_RULE}")
[[ -n "${TASKS:-}" ]] && args+=(--tasks "${TASKS}")
case "${source}" in
    rep*) run="${RUNS[$((${source#rep} - 1))]}"
          args+=(--export "${run}/planner_export.npz" --run "${run}") ;;
    oracle) args+=(--export "${RUNS[0]}/planner_export.npz" --run "${RUNS[0]}"
                   --source oracle --oracle "${OUT}/sources/oracle.npz") ;;
    random) args+=(--export "${RUNS[0]}/planner_export.npz" --run "${RUNS[0]}"
                   --source random --seed 0) ;;
esac
echo "== ${DS} ${source} ${setup} ${planner} $(date +%T)"
.venv-local/bin/python planner/plan_eval.py "${args[@]}"
echo "== done $(date +%T)"
