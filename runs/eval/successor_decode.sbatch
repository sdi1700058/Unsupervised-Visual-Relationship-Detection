#!/usr/bin/env bash
# Decode stacks of latents with the trained decoder of their runs.
#
#   sbatch --export=ALL,RUN=<run dir>,STACK=<stack.npy> runs/eval/successor_decode.sbatch
#   sbatch --export=ALL,LIST=<pairs.txt> runs/eval/successor_decode.sbatch
#
# LIST is a file with one "RUN STACK" pair on each line. The job decodes all
# pairs in turn, so many short decodes share one job (Sherlock rule 10).
# The job skips blank lines and lines that start with #. For a long list,
# give a larger --time on the sbatch line.
#
# Output: <stack>_boxes.npy beside each stack. The job asks for AMD Rome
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
export TMPDIR="${TMPDIR:-$PWD/.claude/tmp}" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.claude/tmp/mpl"

decode() {
    [[ -n "$1" && -f "$2" ]] || { echo "FATAL: no run '$1' or no stack file '$2'" >&2; exit 2; }
    venv/bin/python model/latents/decode_any.py "$1" --latents "$2" --out "${2%.npy}_boxes.npy"
}

if [[ -n "${LIST:-}" ]]; then
    [[ -f "$LIST" ]] || { echo "FATAL: no list file '$LIST'" >&2; exit 2; }
    pairs=()
    while read -r run stack rest || [[ -n "$run" ]]; do
        [[ -z "$run" || "$run" == \#* ]] && continue
        [[ -z "$rest" ]] || { echo "FATAL: more than RUN STACK on a line of $LIST" >&2; exit 2; }
        [[ -n "$run" && -f "$stack" ]] || { echo "FATAL: no run '$run' or no stack file '$stack'" >&2; exit 2; }
        pairs+=("$run" "$stack")
    done < "$LIST"
    (( ${#pairs[@]} > 0 )) || { echo "FATAL: $LIST holds no pair" >&2; exit 2; }
    for (( k = 0; k < ${#pairs[@]}; k += 2 )); do
        echo "decode $((k / 2 + 1)) of $(( ${#pairs[@]} / 2 )): ${pairs[k+1]}"
        decode "${pairs[k]}" "${pairs[k+1]}"
    done
else
    [[ -n "${RUN:-}" && -f "${STACK:-}" ]] || { echo "FATAL: set LIST, or RUN and STACK" >&2; exit 2; }
    decode "${RUN}" "${STACK}"
fi
