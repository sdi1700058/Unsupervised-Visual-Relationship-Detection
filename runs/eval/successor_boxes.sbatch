#!/usr/bin/env bash
# The box error of successor prediction (metrics/successor_boxes.py), for
# the three repeats of one dataset.
#
# For each repeat: write the predicted, start and true successor latents
# (`successor_boxes.py write`), decode them with the trained decoder of
# that repeat (the steps of runs/eval/successor_decode.sbatch, run here in
# the same job), then score the decoded boxes against the true boxes
# (`successor_boxes.py score`). Output:
# ${OUT}/${DS}/successor/boxes/rep<r>/{pred.npz,stack.npy,stack_boxes.npy,score.json}.
#
#   sbatch --export=ALL,DS=se,OUT=workbench/eval/pipeline/<date> \
#       runs/eval/successor_boxes.sbatch
#
# Inputs: DS, OUT, as in runs/eval/evaluate.sbatch. Run evaluate.sbatch
# first, so that ${OUT}/${DS}/runs.txt holds the three repeats. AMD Rome
# nodes, because the decoder output depends on the CPU type for some rows.
#SBATCH --job-name=successor-boxes
#SBATCH --partition=normal
#SBATCH --constraint=CPU_GEN:RME
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f metrics/successor_boxes.py ]] || { echo "FATAL: submit from the public root" >&2; exit 2; }
[[ -n "${DS:-}" && -n "${OUT:-}" ]] || { echo "FATAL: set DS and OUT" >&2; exit 2; }
export TMPDIR="${PWD}/.claude/tmp" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${PWD}/.claude/tmp/mpl"
PY=.venv-local/bin/python
OUT="${OUT}/${DS}"
[[ -f "${OUT}/runs.txt" ]] || { echo "FATAL: no ${OUT}/runs.txt, run evaluate.sbatch first" >&2; exit 2; }
mapfile -t RUNS < "${OUT}/runs.txt"
(( ${#RUNS[@]} == 3 )) || echo "WARNING: ${#RUNS[@]} runs, not 3"

failed=0
r=0
for run in "${RUNS[@]}"; do
    r=$((r + 1))
    E="${run}/planner_export.npz"
    BOXOUT="${OUT}/successor/boxes/rep${r}"
    mkdir -p "${BOXOUT}"
    echo "== ${DS} rep${r}: write $(date +%T)"
    ${PY} metrics/successor_boxes.py write --dataset "${DS}" --export "${E}" \
        --run "${run}" --out "${BOXOUT}" || { echo "FAILED write rep${r}"; failed=$((failed + 1)); continue; }
    echo "== ${DS} rep${r}: decode $(date +%T)"
    venv/bin/python model/latents/decode_any.py "${run}" \
        --latents "${BOXOUT}/stack.npy" --out "${BOXOUT}/stack_boxes.npy" \
        || { echo "FAILED decode rep${r}"; failed=$((failed + 1)); continue; }
    echo "== ${DS} rep${r}: score $(date +%T)"
    ${PY} metrics/successor_boxes.py score --pred "${BOXOUT}/pred.npz" \
        --decoded "${BOXOUT}/stack_boxes.npy" --export "${E}" \
        > "${BOXOUT}/score.json" || { echo "FAILED score rep${r}"; failed=$((failed + 1)); continue; }
done
echo "== ${DS} done $(date +%T), ${failed} failed"
[[ "${failed}" -eq 0 ]]
