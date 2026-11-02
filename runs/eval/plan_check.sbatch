#!/usr/bin/env bash
# Decode the plans of each source and judge them valid (plan 4b).
#
#   sbatch --export=ALL,LIST=<list.txt> runs/eval/plan_check.sbatch
#
# LIST has one "PLANS_JSON RUN_DIR EXPORT" line for each source. EXPORT is
# the learned export of RUN_DIR. The job skips blank lines and lines that
# start with #. Do not put the oracle plans in LIST: table reads them as
# they are.
#
# Output: <plans>_checked.json and <plans>_checked.md beside each plans file.
# The job asks for AMD Rome nodes, because the decoder output depends on the
# CPU type for some rows.
#SBATCH --job-name=plan-check
#SBATCH --partition=normal
#SBATCH --constraint=CPU_GEN:RME
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f planner/plan_check.py ]] || { echo "FATAL: submit from the public root" >&2; exit 2; }
[[ -f "${LIST:-}" ]] || { echo "FATAL: set LIST to a list file" >&2; exit 2; }
export TMPDIR="${TMPDIR:-$PWD/.claude/tmp}" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.claude/tmp/mpl"

lines=()
while read -r plans run export rest || [[ -n "$plans" ]]; do
    [[ -z "$plans" || "$plans" == \#* ]] && continue
    [[ -z "$rest" && -f "$plans" && -d "$run" && -f "$export" ]] \
        || { echo "FATAL: bad line of $LIST: $plans $run $export $rest" >&2; exit 2; }
    lines+=("$plans $run $export")
done < "$LIST"
(( ${#lines[@]} > 0 )) || { echo "FATAL: $LIST holds no line" >&2; exit 2; }

for (( k = 0; k < ${#lines[@]}; k++ )); do
    read -r plans run export <<< "${lines[k]}"
    echo "check $((k + 1)) of ${#lines[@]}: $plans"
    venv/bin/python -m planner.plan_check check "$plans" "$run" "$export"
done
