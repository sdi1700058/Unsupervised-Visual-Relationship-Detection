#!/usr/bin/env bash
# Triplet mAP of the four rungs, in parallel, in one job.
#
# One task for each rung (SE, KIT, HA-ViD, VidVRD), all into one directory.
# KIT takes 41 s and 0.57 GB (2026-10-25), so 30 minutes and 4 GB are ample.
# srun uses --export=ALL, because an interactive allocation exports nothing.
#
#   sbatch --export=ALL,OUT=workbench/eval/triplet/2026-10-25 \
#          runs/eval/triplet_eval.sbatch
#
# Inside an allocation with at least 4 CPUs, the same file runs as four
# steps of that allocation, with no new job:
#
#   SLURM_SUBMIT_DIR=$PWD OUT=workbench/eval/triplet/2026-10-25 \
#       bash runs/eval/triplet_eval.sbatch
#
# Inputs:
#   OUT   the output directory, default workbench/eval/triplet/<today>
#SBATCH --job-name=triplet-eval
#SBATCH --partition=normal
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

OUT="${OUT:-workbench/eval/triplet/$(date +%F)}"
export TMPDIR="${PWD}/.claude/tmp"
mkdir -p "${OUT}" logs "${TMPDIR}"

echo "out   ${OUT}"
echo "job   ${SLURM_JOB_ID:-none}"

pids=()
for rung in se kit havid vidvrd; do
    srun --ntasks=1 --cpus-per-task=1 --exact --export=ALL \
        --output="logs/triplet-eval-%j-${rung}.out" \
        --error="logs/triplet-eval-%j-${rung}.err" \
        .venv-local/bin/python metrics/triplet_eval.py \
        --dataset "${rung}" --out "${OUT}" &
    pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done

ls -la "${OUT}"
echo "exit ${status}"
exit "${status}"
