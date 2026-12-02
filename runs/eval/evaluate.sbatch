#!/usr/bin/env bash
# Run triplet mAP and successor prediction of one dataset on its sources,
# and write the oracle and random sources that the planning runs read.
#
# Sources: output (the three repeats of the learned run), ground truth (the
# oracle export) and random (each bit 1 with chance 0.5, seed 0).
# Evaluations: triplet mAP and ivt (VidVRD evaluator) and successor
# prediction (Cube-Space AE). The planning runs are runs/eval/plan_runs.sbatch.
#
#   sbatch --export=ALL,DS=se,OUT=workbench/eval/pipeline/<date> runs/eval/evaluate.sbatch
#
# Inputs:
#   DS    se, havid, vidvrd or kit
#   OUT   the output folder, one subfolder for each dataset
#   RUN_LIST  optional, a file with one run folder on each line (a test)
#   SCORING   optional, 1 (the default) or 0. With 0, the job writes the oracle
#             and random sources and runs successor prediction, and it skips
#             the triplet and ivt steps. Use 0 when runs/eval/score_sources.sbatch
#             scores the sources.
# The learned runs are the zs0 runs on the official split of the grid.
# KIT uses out/learnability/zs0 (held-out person s4, hash 683f31).
# Each run needs planner_export.npz (runs/eval/export_runs.sbatch).
#SBATCH --job-name=evaluate
#SBATCH --partition=normal
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f metrics/triplet_eval.py ]] || { echo "FATAL: submit from the public root" >&2; exit 2; }
[[ -n "${DS:-}" && -n "${OUT:-}" ]] || { echo "FATAL: set DS and OUT" >&2; exit 2; }
[[ "${SCORING:-1}" == 0 || "${SCORING:-1}" == 1 ]] || { echo "FATAL: set SCORING to 0 or 1" >&2; exit 2; }
export TMPDIR="${PWD}/.claude/tmp" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${PWD}/.claude/tmp/mpl"
PY=.venv-local/bin/python
OUT="${OUT}/${DS}"
mkdir -p "${OUT}/triplet" "${OUT}/successor" "${OUT}/sources"

declare -A STEM=([se]=se-234clips [havid]=havid-roles-140clips
                 [vidvrd]=vidvrd-official269 [kit]=kit3d-roles199)
if [[ -n "${RUN_LIST:-}" ]]; then
    mapfile -t RUNS < "${RUN_LIST}"
elif [[ "${DS}" == kit ]]; then
    mapfile -t RUNS < <(ls -d out/learnability/zs0/rep*/video/vidvrd/*"${STEM[kit]}"*683f31)
else
    mapfile -t RUNS < <(ls -d out/grid-2026-10-30/zs0/official/rep*/video/vidvrd/*"${STEM[$DS]}"*)
fi
for run in "${RUNS[@]}"; do
    [[ -f "${run}/planner_export.npz" ]] || { echo "FATAL: no export in ${run}" >&2; exit 2; }
done
printf '%s\n' "${RUNS[@]}" > "${OUT}/runs.txt"
echo "== ${DS}: ${#RUNS[@]} runs, $(date +%T)"

FIRST="${RUNS[0]}"
E1="${FIRST}/planner_export.npz"
N=$(${PY} -c "import numpy as np; print(np.load('${E1}')['gt_boxes'].shape[1])")
# The truth folder comes from the one dataset table, metrics/triplet_eval.py.
ANN=$(${PY} -c "from metrics.triplet_eval import dataset_spec as spec; print(spec('${DS}', export='${E1}', run='${FIRST}')['truth'])")
ORACLE="${OUT}/sources/oracle.npz"
RANDOM_EXPORT="${OUT}/sources/random_seed0.npz"
${PY} planner/oracle_source.py "${ANN}" "${E1}" "${ORACLE}" --max-objects "${N}"
${PY} metrics/sources.py "${E1}" "${RANDOM_EXPORT}" --source random --seed 0

# Each step writes its own log, and a failed step does not stop the others.
# A subshell inherits set -e, so each step in it ends with "|| rc=1".
step() {
    local name=$1; shift
    if "$@" > "${OUT}/log_${name}.txt" 2>&1; then echo "ok ${name} $(date +%T)"
    else echo "FAILED ${name}, see ${OUT}/log_${name}.txt"; return 1; fi
}

pids=()
if [[ "${SCORING:-1}" == 1 ]]; then
    r=0
    for run in "${RUNS[@]}"; do
        r=$((r + 1))
        E="${run}/planner_export.npz"
        ( rc=0
          step "triplet_rep${r}" ${PY} metrics/triplet_eval.py --dataset "${DS}" \
              --export "${E}" --run "${run}" --out "${OUT}/triplet/rep${r}" || rc=1
          step "ivt_rep${r}" ${PY} metrics/ivt_eval.py --dataset "${DS}" \
              --export "${E}" --run "${run}" --out "${OUT}/triplet/rep${r}" || rc=1
          exit "${rc}" ) &
        pids+=("$!")
    done
    ( rc=0
      step triplet_random ${PY} metrics/triplet_eval.py --dataset "${DS}" \
          --export "${RANDOM_EXPORT}" --run "${FIRST}" --out "${OUT}/triplet/random" || rc=1
      step ivt_random ${PY} metrics/ivt_eval.py --dataset "${DS}" \
          --export "${RANDOM_EXPORT}" --run "${FIRST}" --out "${OUT}/triplet/random" || rc=1
      exit "${rc}" ) &
    pids+=("$!")
fi
PAIRS=()
for run in "${RUNS[@]}"; do PAIRS+=(--pair "${run}/planner_export.npz" "${run}"); done
step successor ${PY} metrics/successor_run.py --dataset "${DS}" "${PAIRS[@]}" \
    --oracle "${ORACLE}" --det --out "${OUT}/successor" &
pids+=("$!")

failed=0
for pid in "${pids[@]}"; do wait "${pid}" || failed=$((failed + 1)); done
echo "== ${DS} done $(date +%T), ${failed} failed"
[[ "${failed}" -eq 0 ]]
