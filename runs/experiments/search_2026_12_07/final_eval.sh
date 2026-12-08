#!/usr/bin/env bash
# The test evaluation of the winners of the search of 2026-12-07, for the
# row "FOSAE tuned" of the main tables. This script is not a job. Run it
# once from the public root, after the jobs "after2": it only submits jobs.
#
#   DRY_RUN=1 bash runs/experiments/search_2026_12_07/final_eval.sh   # print only
#   bash runs/experiments/search_2026_12_07/final_eval.sh             # submit
#
# For each dataset, the script reads IDS_DIR/winner_<ds>.json and writes
# OUT/<name>/runs.txt with the 3 runs of the winner: the rung-1 run and the
# two rung-2 seeds. <name> is kit for kit3d. Then it submits, as
# runs/eval/kit_fold_pipeline.sh does:
#   0. export_runs.sbatch, only when a run has no planner_export.npz.
#   1. evaluate.sbatch with RUN_LIST and SCORING=0 (after 0): the oracle
#      source, the random source and the successor prediction.
#   2. After 1: plan_runs_by_rule.sbatch with the default setting of the
#      main table: blind A*, 10 min, 8 GB, weakest_train, the test clips,
#      the shared test task file OUT_MAIN/<name>/tasks_<name>.json, the
#      sources rep1 rep2 rep3, PLANS=plans_10m_shared.
#   3. After 1: score_sources.sbatch for rep1 rep2 rep3 (triplet and ivt).
# At the end, one finish.sbatch job (CLIPS=test, TABLES=0) after the plan
# jobs of every dataset (afterany), because finish.sbatch reads every
# dataset folder of OUT.
#
# The script checks every dataset before it submits anything. It stops when
# a winner file has not 3 runs, or when OUT/<name>/runs.txt exists already.
# Optional inputs: DATASETS (default "kit3d se havid vidvrd"), IDS_DIR
# (default workbench/eval/training/2026-12-07-search), OUT (default
# workbench/eval/pipeline/2026-12-07-tuned), LOG (default OUT/submit.log),
# DRY_RUN=1.
set -eo pipefail
[ -f model/train/strips.py ] || { echo "FATAL: run from the public root" >&2; exit 2; }
read -r -a DATASETS <<< "${DATASETS:-kit3d se havid vidvrd}"
IDS_DIR="${IDS_DIR:-workbench/eval/training/2026-12-07-search}"
OUT="${OUT:-workbench/eval/pipeline/2026-12-07-tuned}"
OUT_MAIN="${OUT_MAIN:-workbench/eval/pipeline/2026-11-01}"
DRY="${DRY_RUN:-0}"
if [[ "${DRY}" == 1 ]]; then LOG="${LOG:-/dev/null}"; else LOG="${LOG:-${OUT}/submit.log}"; fi
PLANS=plans_10m_shared
SOURCES="rep1 rep2 rep3"
PY=.venv-local/bin/python3
[ -x "${PY}" ] || PY=python3
declare -A NAME=([se]=se [havid]=havid [vidvrd]=vidvrd [kit3d]=kit)
# The rules of the main table (workbench/scripts/experiments/2026-11-26-plan-runs.sh).
declare -A RULES=(
  [se]="S1_action S4_relation S6_whole_clip general_k2 general_k4 general_k7 general_k14"
  [havid]="S2_action S7_atomic general_k2 general_k4 general_k7 general_k14"
  [kit]="S3_action S4_relation S7_atomic general_k2 general_k4 general_k7 general_k14"
  [vidvrd]="S4_relation S6_whole_clip S8_relation_segment general_k2 general_k4 general_k7 general_k14")

declare -A RUNS_OF RULES_OF NEEDS_EXPORT
for ds in "${DATASETS[@]}"; do
    name="${NAME[$ds]:-}"
    [[ -n "${name}" ]] || { echo "FATAL: unknown dataset ${ds}" >&2; exit 2; }
    wj="${IDS_DIR}/winner_${ds}.json"
    runs="$("${PY}" -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["winner_runs"]))' "${wj}")" \
        || { echo "FATAL: no winner file ${wj}" >&2; exit 2; }
    mapfile -t runs <<< "${runs}"
    [[ "${#runs[@]}" -eq 3 && -n "${runs[2]}" ]] || { echo "FATAL: ${wj} has ${#runs[@]} runs, not 3" >&2; exit 2; }
    NEEDS_EXPORT[$ds]=0
    for run in "${runs[@]}"; do
        [[ -d "${run}" ]] || { echo "FATAL: no run folder ${run}" >&2; exit 2; }
        [[ -f "${run}/planner_export.npz" ]] || NEEDS_EXPORT[$ds]=1
    done
    [[ ! -e "${OUT}/${name}/runs.txt" ]] || {
        echo "FATAL: ${OUT}/${name}/runs.txt exists, ${ds} is submitted already" >&2; exit 2; }
    tasks="${OUT_MAIN}/${name}/tasks_${name}.json"
    RULES_OF[$ds]="$("${PY}" -c '
import json, sys
tasks = json.load(open(sys.argv[1]))["tasks"]
print(" ".join(r for r in sys.argv[2:] if tasks.get(r)))' "${tasks}" ${RULES[$name]})" \
        || { echo "FATAL: no test task file ${tasks}" >&2; exit 2; }
    RUNS_OF[$ds]="$(printf '%s\n' "${runs[@]}")"
done

NDRY=0
SUB_ID=""
sub () {  # sbatch arguments; the id goes to SUB_ID
    echo "sbatch --parsable $*" >&2
    if [[ "${DRY}" == 1 ]]; then
        NDRY=$((NDRY + 1)); SUB_ID="dry-${NDRY}"
    else
        SUB_ID="$(sbatch --parsable "$@" < /dev/null)" || { echo "FATAL: sbatch failed: $*" >&2; exit 1; }
        SUB_ID="${SUB_ID%%;*}"
    fi
}

mkdir -p "$(dirname "${LOG}")"
echo "== $(date '+%F %T') public $(git rev-parse --short HEAD 2>/dev/null || echo unknown), the tuned FOSAE ${DATASETS[*]}$([[ "${DRY}" == 1 ]] && echo ' DRY RUN')" >> "${LOG}"
PLAN_IDS=()
for ds in "${DATASETS[@]}"; do
    name="${NAME[$ds]}"
    list="${OUT}/${name}/runs.txt"
    if [[ "${DRY}" != 1 ]]; then
        mkdir -p "${OUT}/${name}"
        echo "${RUNS_OF[$ds]}" > "${list}"
    fi
    dep=()
    if [[ "${NEEDS_EXPORT[$ds]}" == 1 ]]; then
        sub --job-name="tuned-export-${name}" --export="ALL,LIST=${list}" runs/eval/export_runs.sbatch
        echo "export ${ds}: ${SUB_ID}" | tee -a "${LOG}"
        dep=(--dependency="afterok:${SUB_ID}")
    fi
    sub "${dep[@]}" --job-name="tuned-eval-${name}" \
        --export="ALL,DS=${name},OUT=${OUT},RUN_LIST=${list},SCORING=0" runs/eval/evaluate.sbatch
    ev="${SUB_ID}"
    echo "evaluate ${ds} (runs ${list}): ${ev}" | tee -a "${LOG}"
    read -r -a r <<< "${RULES_OF[$ds]}"
    read -r -a s <<< "${SOURCES}"
    sub --dependency="afterok:${ev}" --time=6:00:00 --array=0-$(( ${#r[@]} * ${#s[@]} - 1 )) \
        --job-name="tuned-plan-${name}" \
        --export="ALL,DS=${name},OUT=${OUT},RULES=${RULES_OF[$ds]},SOURCES_LIST=${SOURCES},TASKS=${OUT_MAIN}/${name}/tasks_${name}.json,PLANS=${PLANS}" \
        runs/eval/plan_runs_by_rule.sbatch
    PLAN_IDS+=("${SUB_ID}")
    echo "plan ${ds} rules [${RULES_OF[$ds]}] sources [${SOURCES}] ${PLANS} (after ${ev}): ${SUB_ID}" | tee -a "${LOG}"
    sub --dependency="afterok:${ev}" --array=0-$(( ${#s[@]} - 1 )) --job-name="tuned-score-${name}" \
        --export="ALL,DS=${name},OUT=${OUT},SOURCES_LIST=${SOURCES}" runs/eval/score_sources.sbatch
    echo "score ${ds} sources [${SOURCES}] (after ${ev}): ${SUB_ID}" | tee -a "${LOG}"
done
sub --dependency="afterany:$(IFS=:; echo "${PLAN_IDS[*]}")" --job-name=tuned-finish \
    --export="ALL,OUT=${OUT},PLANS=${PLANS},CLIPS=test,TABLES=0,SOURCES_LIST=${SOURCES}" runs/eval/finish.sbatch
echo "finish ${PLANS} (after ${PLAN_IDS[*]}): ${SUB_ID}" | tee -a "${LOG}"
