#!/usr/bin/env bash
# Run only the ivt step of evaluate.sbatch for one dataset, on its four
# sources: the three repeats of the learned run and random. Use this job
# when the ivt step of an evaluate job did not finish. The other steps of
# evaluate.sbatch and their files stay as they are.
#
#   sbatch -J ivt-only-vidvrd \
#       --export=ALL,DS=vidvrd,OUT=workbench/eval/pipeline/2026-11-01 \
#       runs/eval/ivt_only.sbatch
#
# Inputs:
#   DS    se, havid, vidvrd or kit
#   OUT   the output folder of evaluate.sbatch, one subfolder for each dataset
# The job reads OUT/DS/runs.txt and OUT/DS/sources/random_seed0.npz, which
# evaluate.sbatch wrote. The command lines are those of evaluate.sbatch.
#
# WHY THESE LIMITS. Measured on 2026-11-04 on VidVRD, with the one search
# of the class table in metrics/ivt_eval.py: 0.013 s for each frame row of
# the package. One source has 8 predictors and 50490 frame rows for each
# predictor, so about 1.5 h. 4 h gives a margin of more than 2. Four VidVRD
# sources used 25 GB together (MaxRSS of job 51132104), so 40 GB.
# Optional: SOURCES, a subset of "rep1 rep2 rep3 random" (the default).
#SBATCH --job-name=ivt-only
#SBATCH --partition=normal
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f metrics/ivt_eval.py ]] || { echo "FATAL: submit from the public root" >&2; exit 2; }
[[ -n "${DS:-}" && -n "${OUT:-}" ]] || { echo "FATAL: set DS and OUT" >&2; exit 2; }
export TMPDIR="${PWD}/.claude/tmp" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${PWD}/.claude/tmp/mpl"
PY=.venv-local/bin/python
OUT="${OUT}/${DS}"
RANDOM_EXPORT="${OUT}/sources/random_seed0.npz"
[[ -f "${OUT}/runs.txt" && -f "${RANDOM_EXPORT}" ]] || {
    echo "FATAL: no runs.txt or random source in ${OUT}, run evaluate.sbatch first" >&2; exit 2; }
mapfile -t RUNS < "${OUT}/runs.txt"
FIRST="${RUNS[0]}"
echo "== ${DS}: ${#RUNS[@]} runs, $(date +%T), job ${SLURM_JOB_ID:-none} on $(hostname)"

# Each step writes its own log, and a failed step does not stop the others.
step() {
    local name=$1; shift
    if "$@" > "${OUT}/log_${name}.txt" 2>&1; then echo "ok ${name} $(date +%T)"
    else echo "FAILED ${name}, see ${OUT}/log_${name}.txt"; return 1; fi
}

pids=()
for source in ${SOURCES:-rep1 rep2 rep3 random}; do
    if [[ "${source}" == random ]]; then
        file="${RANDOM_EXPORT}" run="${FIRST}"
    else
        run="${RUNS[$((${source#rep} - 1))]}" file="${run}/planner_export.npz"
    fi
    step "ivt_${source}" ${PY} metrics/ivt_eval.py --dataset "${DS}" \
        --export "${file}" --run "${run}" --out "${OUT}/triplet/${source}" &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do wait "${pid}" || failed=$((failed + 1)); done
echo "== ${DS} done $(date +%T), ${failed} failed"
[[ "${failed}" -eq 0 ]]
