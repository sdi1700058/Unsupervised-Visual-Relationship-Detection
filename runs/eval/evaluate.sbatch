#!/usr/bin/env bash
# Run triplet mAP and successor prediction of one dataset on its sources,
# and write the oracle and random sources that the planning runs read.
#
# Sources: output (the three repeats of the learned run), ground truth (the
# oracle export) and random (each bit 1 with chance 0.5, seed 0).
# Evaluations: triplet mAP and ivt (VidVRD evaluator) and successor
# prediction (Cube-Space AE). The planning runs are runs/eval/plan_runs.sbatch.
#
#   sbatch --export=ALL,DS=se,OUT=workbench/eval/pipeline/2026-11-01 runs/eval/evaluate.sbatch
#
# Inputs:
#   DS    se, havid, vidvrd or kit
#   OUT   the output folder, one subfolder for each dataset
#   RUN_LIST  optional, a file with one run folder on each line (a test)
# The learned runs are the zs0 runs on the official split of the grid of
# 2026-10-30. KIT uses out/learnability/zs0 (held-out person s4, hash 683f31).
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
export TMPDIR="${PWD}/.claude/tmp" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${PWD}/.claude/tmp/mpl"
PY=.venv-local/bin/python
OUT="${OUT}/${DS}"
mkdir -p "${OUT}/triplet" "${OUT}/successor" "${OUT}/sources"

declare -A STEM=([se]=se-234clips [havid]=havid-roles-140clips
                 [vidvrd]=vidvrd-official269 [kit]=kit3d-roles199)
declare -A ANN=([se]=data/video/something_else/vidvrd_format/annotations
                [havid]=data/video/ha_vid/vidvrd_format/annotations_roles
                [vidvrd]=data/video/vidvrd/official/annotations
                [kit]=data/video/kit_bimanual/vidvrd_format_3d/annotations_roles)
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
ORACLE="${OUT}/sources/oracle.npz"
RANDOM_EXPORT="${OUT}/sources/random_seed0.npz"
${PY} planner/oracle_source.py "${ANN[$DS]}" "${E1}" "${ORACLE}" --max-objects "${N}"
${PY} metrics/sources.py "${E1}" "${RANDOM_EXPORT}" --source random --seed 0

# Each step writes its own log, and a failed step does not stop the others.
step() {
    local name=$1; shift
    if "$@" > "${OUT}/log_${name}.txt" 2>&1; then echo "ok ${name} $(date +%T)"
    else echo "FAILED ${name}, see ${OUT}/log_${name}.txt"; return 1; fi
}

pids=()
r=0
for run in "${RUNS[@]}"; do
    r=$((r + 1))
    E="${run}/planner_export.npz"
    ( step "triplet_rep${r}" ${PY} metrics/triplet_eval.py --dataset "${DS}" \
          --export "${E}" --run "${run}" --out "${OUT}/triplet/rep${r}"
      step "ivt_rep${r}" ${PY} metrics/ivt_eval.py --dataset "${DS}" \
          --export "${E}" --run "${run}" --out "${OUT}/triplet/rep${r}" ) &
    pids+=("$!")
done
( step triplet_random ${PY} metrics/triplet_eval.py --dataset "${DS}" \
      --export "${RANDOM_EXPORT}" --run "${FIRST}" --out "${OUT}/triplet/random"
  step ivt_random ${PY} metrics/ivt_eval.py --dataset "${DS}" \
      --export "${RANDOM_EXPORT}" --run "${FIRST}" --out "${OUT}/triplet/random" ) &
pids+=("$!")
PAIRS=()
for run in "${RUNS[@]}"; do PAIRS+=(--pair "${run}/planner_export.npz" "${run}"); done
step successor ${PY} metrics/successor_run.py --dataset "${DS}" "${PAIRS[@]}" \
    --oracle "${ORACLE}" --det --out "${OUT}/successor" &
pids+=("$!")

failed=0
for pid in "${pids[@]}"; do wait "${pid}" || failed=$((failed + 1)); done
echo "== ${DS} done $(date +%T), ${failed} failed"
[[ "${failed}" -eq 0 ]]
