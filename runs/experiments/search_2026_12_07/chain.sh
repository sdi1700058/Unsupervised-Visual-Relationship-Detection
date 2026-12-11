#!/usr/bin/env bash
# The CPU jobs of the chain of the search of 2026-12-07. submit.sh submits
# them with a dependency afterany on the real ids of the training jobs.
#
#   chain.sh next <ds>    after rung 1 of <ds>:
#     1. select_best.py top --allow-missing, written to IDS_DIR/top_<ds>.json.
#     2. STAGE=2 of <ds> (submit.sh), which submits the job "after2".
#     3. The exports (planner_export.npz) of every rung-1 run, in this job.
#     4. For each rung-1 run with an export: ROOT/val-plans/<ds>/cfg<i>/<name>/
#        runs.txt and one plan_runs_by_rule.sbatch array on the validation
#        clips (blind A*, 60 s, 4 GB, the shared validation task file, the
#        rules of <name> with validation tasks). <name> is kit for kit3d.
#   chain.sh after2 <ds>  after rung 2 of <ds>:
#     1. select_best.py winner --allow-missing, written to IDS_DIR/winner_<ds>.json.
#     2. STAGE=long of <ds> (not kit3d).
#     3. The exports of every rung-2 run, in this job, for final_eval.sh.
#
# One export used 19 to 22 GB (MaxRSS of 5 export-runs jobs, sacct), so the
# job asks for 32 GB. The exports also make the job last more than 10 minutes.
# Inputs through the environment (submit.sh sets them): ROOT, CONFIGS_JSON,
# IDS_DIR, LOG, TRAIN_RUNG, SEARCH_DIR. For a test: EXPORT_RUNS, PLAN_SBATCH,
# TASKS_DIR.
#SBATCH --job-name=search-chain
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f model/train/strips.py ] || { echo "FATAL: submit from the public root" >&2; exit 2; }
step="${1:-}" ds="${2:-}"
case "${step}" in next|after2) ;; *) echo "usage: chain.sh next|after2 <ds>" >&2; exit 2 ;; esac
declare -A NAME=([se]=se [havid]=havid [vidvrd]=vidvrd [kit3d]=kit)
declare -A TAG=([se]=official [havid]=official [vidvrd]=official [kit3d]=fold-s4)
[[ -n "${NAME[$ds]:-}" ]] || { echo "FATAL: unknown dataset '${ds}'" >&2; exit 2; }
name="${NAME[$ds]}"

SEARCH_DIR="${SEARCH_DIR:-runs/experiments/search_2026_12_07}"
export ROOT="${ROOT:-out/search-2026-12-07}"
export CONFIGS_JSON="${CONFIGS_JSON:-${SEARCH_DIR}/configs.json}"
export IDS_DIR="${IDS_DIR:-workbench/eval/training/2026-12-07-search}"
export LOG="${LOG:-${IDS_DIR}/submit.log}"
export TRAIN_RUNG="${TRAIN_RUNG:-workbench/scripts/train/train_rung.sh}"
EXPORT_RUNS="${EXPORT_RUNS:-runs/eval/export_runs.sbatch}"
PLAN_SBATCH="${PLAN_SBATCH:-runs/eval/plan_runs_by_rule.sbatch}"
TASKS_DIR="${TASKS_DIR:-workbench/eval/pipeline/2026-11-01}"
export TMPDIR="${PWD}/.claude/tmp" PYTHONDONTWRITEBYTECODE=1
PY=.venv-local/bin/python3
[ -x "${PY}" ] || PY=python3
mkdir -p "${IDS_DIR}" logs
# The rules of each dataset, as in workbench/scripts/experiments/2026-12-07-val-runs.sh.
declare -A RULES=(
  [se]="S1_action S4_relation S6_whole_clip general_k2 general_k4 general_k7 general_k14"
  [havid]="S2_action S7_atomic general_k2 general_k4 general_k7 general_k14"
  [kit]="S3_action S4_relation S7_atomic general_k2 general_k4 general_k7 general_k14"
  [vidvrd]="S4_relation S6_whole_clip S8_relation_segment general_k2 general_k4 general_k7 general_k14")

note () { echo "$(date '+%F %T') ${step} ${ds}: $*" | tee -a "${LOG}"; }

runs_of () {  # stage: the training folders of the stage, one on each line
    local d
    for d in "${ROOT}/$1/${ds}/${TAG[$ds]}"/cfg*/rep1/video/vidvrd/*/; do
        [[ -d "${d}" ]] && echo "${d%/}"
    done
    return 0
}

export_all () {  # list file: the exports, one after the other, in this job
    [[ -s "$1" ]] || { note "no run to export"; return 0; }
    LIST="$1" bash "${EXPORT_RUNS}" || note "some exports failed, see the log of this job"
}

rc=0
if [[ "${step}" == next ]]; then
    if "${PY}" "${SEARCH_DIR}/select_best.py" top --root "${ROOT}" --configs "${CONFIGS_JSON}" \
            --dataset "${ds}" --allow-missing --json --out "${IDS_DIR}/top_${ds}.json" > /dev/null; then
        note "top written to ${IDS_DIR}/top_${ds}.json"
        STAGE=2 DS="${ds}" ALLOW_MISSING=1 bash "${SEARCH_DIR}/submit.sh" || { note "rung 2 failed to submit"; rc=1; }
    else
        note "select_best.py top failed, so rung 2 is not submitted"; rc=1
    fi
    list="${ROOT}/val-plans/${ds}/export_list.txt"
    mkdir -p "$(dirname "${list}")"
    runs_of rung1 > "${list}"
    export_all "${list}"
    tasks="${TASKS_DIR}/${name}/tasks_${name}_val.json"
    rules="$("${PY}" -c '
import json, sys
tasks = json.load(open(sys.argv[1]))["tasks"]
print(" ".join(r for r in sys.argv[2:] if tasks.get(r)))' "${tasks}" ${RULES[$name]})" \
        || { note "no validation task file ${tasks}"; exit 1; }
    read -r -a r <<< "${rules}"
    while read -r run; do
        [[ -n "${run}" ]] || continue
        cfg="$(echo "${run}" | sed -n 's|.*/\(cfg[0-9]*\)/rep1/.*|\1|p')"
        [[ -f "${run}/planner_export.npz" ]] || { note "${cfg}: no export, no validation plans"; continue; }
        out="${ROOT}/val-plans/${ds}/${cfg}"
        mkdir -p "${out}/${name}"
        echo "${run}" > "${out}/${name}/runs.txt"
        # One job for each configuration runs the rules one after the other.
        # One rule alone often takes less than 10 minutes (the val-60s jobs
        # of 2026-12-07: mean 4 to 13 minutes), which is too short for one
        # job (Sherlock rule 10).
        id="$(sbatch --parsable --time=4:00:00 --partition=normal --cpus-per-task=1 --mem=12G \
            --job-name="search-valplan-${ds}-${cfg}" \
            --output=logs/%x-%j.out --error=logs/%x-%j.err \
            --export=ALL,DS=${name},OUT=${out},RULES="${rules}",SOURCES_LIST=rep1,CLIPS=val,PLANS=plans_val_60s_shared,TASKS=${tasks},TIME_LIMIT=60s,MEMORY_LIMIT=4G \
            --wrap="rc=0; for k in \$(seq 0 $(( ${#r[@]} - 1 ))); do SLURM_ARRAY_TASK_ID=\$k bash ${PLAN_SBATCH} || rc=1; done; exit \$rc" \
            < /dev/null)" || { note "${cfg}: the plan job failed to submit"; rc=1; continue; }
        echo "${id%%;*} ${cfg}" >> "${IDS_DIR}/ids_valplan_${ds}.txt"
        note "${cfg}: validation plans, rules [${rules}], job ${id%%;*}"
    done < "${list}"
else
    if "${PY}" "${SEARCH_DIR}/select_best.py" winner --root "${ROOT}" --configs "${CONFIGS_JSON}" \
            --dataset "${ds}" --allow-missing --out "${IDS_DIR}/winner_${ds}.json" > /dev/null; then
        note "winner written to ${IDS_DIR}/winner_${ds}.json"
        if [[ "${ds}" != kit3d ]]; then
            STAGE=long DS="${ds}" bash "${SEARCH_DIR}/submit.sh" || { note "the long run failed to submit"; rc=1; }
        fi
    else
        note "select_best.py winner failed"; rc=1
    fi
    list="${ROOT}/rung2/${ds}/export_list.txt"
    mkdir -p "$(dirname "${list}")"
    runs_of rung2 > "${list}"
    export_all "${list}"
fi
exit "${rc}"
