#!/usr/bin/env bash
# Decode a stack of latents with the trained decoder of one run.
#
#   sbatch --export=ALL,RUN=<run dir>,STACK=<stack.npy> runs/eval/successor_decode.sbatch
#
# Output: <stack>_boxes.npy beside the stack. The job asks for AMD Rome
# nodes, because the decoder output depends on the CPU type for some rows.
#SBATCH --job-name=successor-decode
#SBATCH --partition=normal
#SBATCH --constraint=CPU_GEN:RME
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f model/latents/decode_any.py ]] || { echo "FATAL: submit from the public root" >&2; exit 2; }
[[ -n "${RUN:-}" && -f "${STACK:-}" ]] || { echo "FATAL: set RUN and STACK" >&2; exit 2; }
export TMPDIR="${TMPDIR:-$PWD/.claude/tmp}" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.claude/tmp/mpl"
venv/bin/python model/latents/decode_any.py "${RUN}" --latents "${STACK}" --out "${STACK%.npy}_boxes.npy"
