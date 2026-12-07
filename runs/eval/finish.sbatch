#!/usr/bin/env bash
# The last step of the pipeline: judge the plans valid and optimal, and
# write the tables of every dataset. Run it after plan_runs.sbatch.
#
#   sbatch --export=ALL,OUT=workbench/eval/pipeline/<date> runs/eval/finish.sbatch
#
# Optional: PLANS, the plans folder of each dataset (default plans),
# TABLES=0, which skips the triplet and ivt tables, and SOURCES_LIST, the
# sources to check (default rep1 rep2 rep3 random, randomN for seed N).
# CLIPS (test, testval or val, default test) picks the plan files, the files
# plans_<ds>_<source>_<CLIPS>.json. Any other value stops the job with exit
# code 2. With CLIPS other than test, the plan table is plan_table_<CLIPS>
# and not plan_table, so a val table never replaces the test table.
# Plan folders named gt_values* or gt_objects* are found on their own and go
# into the table like the oracle plans: not checked, because they have no
# decoder.
#
# For each dataset in OUT: planner/plan_check.py check on the plans of the
# output and random sources, plan_check table with the oracle and the
# gt_values*/gt_objects* plans, and the triplet and ivt tables. AMD Rome
# nodes, because the decoder output depends on the CPU type for some rows.
#SBATCH --job-name=finish
#SBATCH --partition=normal
#SBATCH --constraint=CPU_GEN:RME
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f planner/plan_check.py ]] || { echo "FATAL: submit from the public root" >&2; exit 2; }
[[ -d "${OUT:-}" ]] || { echo "FATAL: set OUT to the pipeline folder" >&2; exit 2; }
PLANS="${PLANS:-plans}"  # the plans folder of each dataset
CLIPS="${CLIPS:-test}"   # the clip set of the plan files
case "${CLIPS}" in
    test|testval|val) ;;
    *) echo "FATAL: CLIPS is ${CLIPS}, use test, testval or val" >&2; exit 2 ;;
esac
TABLE_STEM=plan_table
[[ "${CLIPS}" == test ]] || TABLE_STEM="plan_table_${CLIPS}"
TABLES="${TABLES:-1}"    # 0 skips the triplet and ivt tables
export TMPDIR="${PWD}/.claude/tmp" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${PWD}/.claude/tmp/mpl"
failed=0

for dir in "${OUT}"/*/; do
    ds=$(basename "${dir}")
    [[ -f "${dir}runs.txt" ]] || continue
    mapfile -t RUNS < "${dir}runs.txt"
    echo "== ${ds} $(date +%T)"
    args=()
    read -r -a CHECK <<< "${SOURCES_LIST:-rep1 rep2 rep3 random}"
    for source in "${CHECK[@]}"; do
        # gt_values*/gt_objects* have no decoder: the block after this loop
        # finds and adds them unchecked. ${source#rep} is not a number for
        # them, which would pick RUNS[-1] below instead of skipping.
        case "${source}" in gt_values*|gt_objects*) continue ;; esac
        if [[ "${source}" == random* ]]; then run="${RUNS[0]}"; else run="${RUNS[$((${source#rep} - 1))]}"; fi
        checked=()
        for plans in "${dir}${PLANS}/${source}"/*/plans_*_"${CLIPS}".json; do
            [[ -f "${plans}" ]] || continue
            if .venv-local/bin/python -m planner.plan_check check "${plans}" "${run}" \
                    "${run}/planner_export.npz" > /dev/null; then
                checked+=("${plans%.json}_checked.json")
            else
                echo "FAILED check ${plans}"; failed=$((failed + 1))
            fi
        done
        (( ${#checked[@]} )) && args+=("${source}=$(IFS=,; echo "${checked[*]}")")
    done
    oracle=("${dir}${PLANS}/oracle"/*/plans_*_"${CLIPS}".json)
    [[ -f "${oracle[0]}" ]] && args+=("oracle=$(IFS=,; echo "${oracle[*]}")")
    # gt_values*/gt_objects* plan folders have no decoder: go in unchecked,
    # like oracle, under the folder name itself (gt_values, gt_values1, ...).
    for gtdir in "${dir}${PLANS}"/gt_values*/ "${dir}${PLANS}"/gt_objects*/; do
        [[ -d "${gtdir}" ]] || continue
        token=$(basename "${gtdir}")
        gtfiles=("${gtdir}"*/plans_*_"${CLIPS}".json)
        [[ -f "${gtfiles[0]}" ]] && args+=("${token}=$(IFS=,; echo "${gtfiles[*]}")")
    done
    (( ${#args[@]} )) && .venv-local/bin/python -m planner.plan_check table \
        "${dir}${PLANS}/${TABLE_STEM}" "${args[@]}" || failed=$((failed + 1))
    [[ "${TABLES}" == 1 ]] || continue
    for t in "${dir}triplet"/*/; do
        .venv-local/bin/python metrics/triplet_eval.py --out "${t}" --tables > "${t}tables.md" || failed=$((failed + 1))
        .venv-local/bin/python metrics/ivt_eval.py --out "${t}" --tables > "${t}ivt_tables.md" || failed=$((failed + 1))
    done
done
echo "== done $(date +%T), ${failed} failed"
[[ "${failed}" -eq 0 ]]
