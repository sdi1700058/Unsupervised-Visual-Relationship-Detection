#!/usr/bin/env bash
# Export the latents, bindings and decoded boxes of many trained runs in one job.
#
# One export takes 1 to 4 minutes on a CPU, so one job for each run is too
# short for the scheduler. This job reads a list of run directories and runs
# `model/latents/export_latents.py` on each, one after the other.
#
#   sbatch --export=ALL,LIST=<file with one run directory on each line> \
#          runs/eval/export_runs.sbatch
#
# Inputs:
#   LIST   a text file, one run directory on each line (each holds net0.h5)
#   FORCE  1 writes the export again when <RUN>/planner_export.npz exists
#   BATCH  states for each call to the model, default 512
#
# Output: <RUN>/planner_export.npz for each run, and one line for each run in
# the log: the run, "ok", "skip" or "FAILED", and the seconds it took.
#SBATCH --job-name=export-runs
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" 2>/dev/null || true
if [[ ! -f model/latents/export_latents.py ]]; then
    echo "FATAL: submit from the public root of the repository." >&2
    exit 2
fi

if [[ -z "${LIST:-}" || ! -f "${LIST}" ]]; then
    echo "FATAL: LIST is not set or is not a file. See the header of this file." >&2
    exit 2
fi

export TMPDIR="${TMPDIR:-$PWD/.claude/tmp}" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR}/mpl"
BATCH="${BATCH:-512}"
failed=0

while IFS= read -r RUN; do
    [[ -z "${RUN}" ]] && continue
    OUT="${RUN}/planner_export.npz"
    if [[ -f "${OUT}" && "${FORCE:-0}" != "1" ]]; then
        echo "skip ${RUN}"
        continue
    fi
    if [[ ! -f "${RUN}/net0.h5" ]]; then
        echo "FAILED ${RUN} (no net0.h5)"
        failed=$((failed + 1))
        continue
    fi
    start=$(date +%s)
    if venv/bin/python model/latents/export_latents.py "${RUN}" \
            -o "${OUT}" --batch "${BATCH}" > "${RUN}/export.log" 2>&1; then
        echo "ok ${RUN} $(( $(date +%s) - start ))s"
    else
        echo "FAILED ${RUN} $(( $(date +%s) - start ))s, see ${RUN}/export.log"
        failed=$((failed + 1))
    fi
done < "${LIST}"

echo "done, ${failed} failed"
[[ "${failed}" -eq 0 ]]
