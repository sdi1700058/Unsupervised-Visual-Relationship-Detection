#!/usr/bin/env bash
# Submit one stage of the search of 2026-12-07 (README.md beside this file).
#
#   STAGE=1     rung 1: every configuration of each dataset at 1000 epochs,
#               SEED = the configuration index. KIT (kit3d) goes first and
#               runs the kit_indexes of configs.json only. After the runs of
#               each dataset, one CPU job "next" (chain.sh) waits for them.
#   STAGE=2     rung 2 of one dataset (DS): the picks of select_best.py top,
#               SEED 100 and 101, 1000 epochs. Then one CPU job "after2".
#   STAGE=long  one run of the winner of one dataset (DS, not kit3d) at 3000
#               epochs, SEED 200. It reads winner_<DS>.json in IDS_DIR.
#
# The script calls the launcher train_rung.sh directly, not through sbatch.
# The npz files exist, so the launcher only submits the GPU job. The script
# reads the real job id from the line "Submitted batch job N" of the
# launcher, and the CPU jobs of the chain wait on these ids.
#
# Run it from the public root:
#
#   DRY_RUN=1 STAGE=1 bash runs/experiments/search_2026_12_07/submit.sh  # print only
#   STAGE=1 bash runs/experiments/search_2026_12_07/submit.sh            # submit
#
# Environment, all optional: STAGE (1, 2 or long, default 1), DS (one of
# kit3d se havid vidvrd, default all for STAGE=1), DRY_RUN=1 (print the
# launcher calls and the sbatch lines, run neither), ROOT (default
# out/search-2026-12-07), IDS_DIR (default
# workbench/eval/training/2026-12-07-search), LOG (default IDS_DIR/submit.log,
# /dev/null for a dry run), CONFIGS_JSON, TRAIN_RUNG (the launcher),
# ALLOW_MISSING=1 (STAGE=2: rank the rung-1 runs that exist), CHAIN=0 (submit
# no CPU job after the runs), WINNER_JSON (STAGE=long).
set -eo pipefail
[ -f model/train/strips.py ] || { echo "FATAL: run from the public root" >&2; exit 2; }

STAGE="${STAGE:-1}"
case "${STAGE}" in
    1) STAGE_DIR=rung1 ;;
    2) STAGE_DIR=rung2 ;;
    long) STAGE_DIR=long ;;
    *) echo "FATAL: STAGE must be 1, 2 or long, not '${STAGE}'" >&2; exit 2 ;;
esac
ALL_DS="kit3d se havid vidvrd"
if [[ -z "${DS:-}" ]]; then
    [[ "${STAGE}" == 1 ]] || { echo "FATAL: STAGE=${STAGE} needs DS" >&2; exit 2; }
    DATASETS="${ALL_DS}"
else
    [[ " ${ALL_DS} " == *" ${DS} "* ]] || { echo "FATAL: DS must be one of ${ALL_DS}, not '${DS}'" >&2; exit 2; }
    DATASETS="${DS}"
fi
[[ "${STAGE}" != long || "${DS}" != kit3d ]] || {
    echo "FATAL: kit3d has no 3000-epoch run (out/learnability/zs0 has them)" >&2; exit 2; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIGS_JSON="${CONFIGS_JSON:-${HERE}/configs.json}"
ROOT="${ROOT:-out/search-2026-12-07}"
IDS_DIR="${IDS_DIR:-workbench/eval/training/2026-12-07-search}"
TRAIN_RUNG="${TRAIN_RUNG:-workbench/scripts/train/train_rung.sh}"
DRY="${DRY_RUN:-0}"
if [[ "${DRY}" == 1 ]]; then LOG="${LOG:-/dev/null}"; else LOG="${LOG:-${IDS_DIR}/submit.log}"; fi
PY=.venv-local/bin/python3
[ -x "${PY}" ] || PY=python3

[ -f "${CONFIGS_JSON}" ] || { echo "FATAL: no configs.json at ${CONFIGS_JSON}" >&2; exit 2; }
[[ "${DRY}" == 1 || -f "${TRAIN_RUNG}" ]] || { echo "FATAL: no launcher at ${TRAIN_RUNG}" >&2; exit 2; }
# sbatch --export splits on commas, so no path of the chain may hold one.
for v in ROOT CONFIGS_JSON IDS_DIR LOG TRAIN_RUNG HERE; do
    [[ "${!v}" != *,* ]] || { echo "FATAL: ${v} holds a comma: ${!v}" >&2; exit 2; }
done

# Read every value into a variable first: a failure inside a process
# substitution would not stop the script.
read_json () { "${PY}" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "${CONFIGS_JSON}" "$1"; }
EPOCH="$(read_json epoch)" || { echo "FATAL: configs.json is not readable" >&2; exit 1; }
LONG_EPOCH="$(read_json long_epoch)"
LONG_SEED="$(read_json long_seed)"
SEEDS="$("${PY}" -c 'import json, sys; print(" ".join(str(s) for s in json.load(open(sys.argv[1]))["stage2_seeds"]))' "${CONFIGS_JSON}")"
[[ "${STAGE}" == long ]] && EPOCH="${LONG_EPOCH}"

# The time limit of each job: twice the longest run of the dataset at the
# budget of the stage (design.md, section 4).
declare -A T_SHORT=([se]=5:00:00 [havid]=4:00:00 [vidvrd]=5:00:00 [kit3d]=13:00:00)
declare -A T_LONG=([se]=14:00:00 [havid]=12:00:00 [vidvrd]=14:00:00)
# GPU memory is measured for U 40 only (7.6 to 7.8 GB), so U 80 runs on the
# GPUs with 16 GB or more. The other runs use the default of train_rung.sh.
GPU_DEFAULT="GPU_GEN:PSC|GPU_GEN:VLT|GPU_GEN:TUR"
GPU_BIG="GPU_SKU:P100_PCIE|GPU_SKU:V100_PCIE|GPU_SKU:V100_SXM2|GPU_SKU:V100S_PCIE"
FIXED="KEEP_BEST=1 A=2 DROPOUT=0 NOISE=0"

R=workbench/scripts/train/rung_ids
L="${PWD}/workbench/scripts/train/split_lists"
declare -A STEM=([se]=se-234clips-12fps-mo3-p48 [havid]=havid-roles-140clips-15fps-mo3-p48
                 [vidvrd]=vidvrd-official269-30fps-mo3-p48 [kit3d]=kit3d-roles199-30fps-mo3-p48)
declare -A FPS=([se]=12 [havid]=15 [vidvrd]=30 [kit3d]=30)
declare -A IDS_FILE=([se]=${R}/se-f6.txt [havid]=${R}/havid-roles.txt
                     [vidvrd]=${R}/vidvrd-official269.txt [kit3d]=${R}/kit3d-roles-takes0-9.txt)
declare -A TAG=([se]=official [havid]=official [vidvrd]=official [kit3d]=fold-s4)
declare -A EXTRA=([se]="" [havid]="" [vidvrd]="MEM=96G CPUS=4" [kit3d]="MEM=96G CPUS=4")
split_env () {  # dataset: the split and data words of the launcher
    case "$1" in
        se) echo "SPLIT_VAL_FILE=${L}/se-official-val.txt SPLIT_TEST_FILE=${L}/se-official-test.txt" ;;
        havid) echo "SPLIT_GROUP=S[0-9]+ SPLIT_VAL=S21 SPLIT_TEST=S04:S19 ANN=data/video/ha_vid/vidvrd_format/annotations_roles FRAMES=data/video/ha_vid/vidvrd_format/frames_15fps" ;;
        vidvrd) echo "SPLIT_VAL_FILE=${L}/vidvrd-official-val.txt SPLIT_TEST_FILE=${L}/vidvrd-official-test.txt ANN=data/video/vidvrd/official/annotations FRAMES=data/video/vidvrd/official/frames_30fps" ;;
        kit3d) echo "SPLIT_GROUP=s[0-9]+ SPLIT_VAL=s3 SPLIT_TEST=s4 ANN=data/video/kit_bimanual/vidvrd_format_3d/annotations_roles FRAMES=data/video/kit_bimanual/vidvrd_format_3d/frames_30fps" ;;
    esac
}

NDRY=0
IDS=()
launch () {  # dataset label U arm-words
    local ds="$1" label="$2" u="$3" words="$4" t gpu id out n
    if [[ "${STAGE}" == long ]]; then t="${T_LONG[$ds]}"; else t="${T_SHORT[$ds]}"; fi
    if [[ "${u}" == 80 ]]; then gpu="${GPU_BIG}"; else gpu="${GPU_DEFAULT}"; fi
    local runs="${ROOT}/${STAGE_DIR}/${ds}/${TAG[$ds]}/${label}"
    local arm="${FIXED} ${words}${EXTRA[$ds]:+ ${EXTRA[$ds]}} JOB_NAME=search-${STAGE_DIR}-${ds}-${label}"
    local -a envs
    read -r -a envs <<< "$(split_env "${ds}")"
    envs=(DATASET="${ds}" STEM="${STEM[$ds]}" FPS="${FPS[$ds]}" PATCH=48 EPOCH="${EPOCH}"
          TIME="${t}" SPLIT=clip REPEATS=1 RUNS_ROOT="${runs}" IDS_FILE="${IDS_FILE[$ds]}"
          GPU_CONSTRAINT="${gpu}" "${envs[@]}" ARM_ARGS="${arm}")
    { printf 'launch'; printf '\t%s' "${envs[@]}"; printf '\n'; } >&2
    if [[ "${DRY}" == 1 ]]; then
        NDRY=$((NDRY + 1)); id="dry-${NDRY}"
    else
        # Clear the split words of the caller: each dataset names its own.
        out="$(env -u ANN -u FRAMES -u SPLIT_GROUP -u SPLIT_VAL -u SPLIT_TEST \
                   -u SPLIT_VAL_FILE -u SPLIT_TEST_FILE -u SEED -u FIRST_REPEAT -u DRY_RUN \
                   "${envs[@]}" bash "${TRAIN_RUNG}" < /dev/null 2>&1)" || {
            echo "${out}" | tail -5 >&2
            echo "FATAL: the launcher failed for ${ds} ${label}; the ids so far are in ${IDS_DIR}" >&2; exit 1; }
        id="$(echo "${out}" | sed -n 's/^Submitted batch job \([0-9][0-9]*\).*/\1/p')"
        n="$(echo "${id}" | command grep -c . || true)"
        [[ "${n}" == 1 ]] || {
            echo "${out}" | tail -5 >&2
            echo "FATAL: ${n} job ids from the launcher for ${ds} ${label}, not 1; the ids so far are in ${IDS_DIR}" >&2; exit 1; }
        echo "${id} ${label}" >> "${IDS_DIR}/ids_${STAGE_DIR}_${ds}.txt"
    fi
    IDS+=("${id}")
    echo "$(date '+%F %T') ${STAGE_DIR} ${ds} ${label} ${id} ${runs}" >> "${LOG}"
}

chain () {  # step dataset: one CPU job after every run in IDS
    local step="$1" ds="$2" id
    [[ "${CHAIN:-1}" == 1 && "${#IDS[@]}" -gt 0 ]] || return 0
    local -a args=(--parsable --dependency="afterany:$(IFS=:; echo "${IDS[*]}")"
        --job-name="search-${step}-${ds}" --partition=normal --cpus-per-task=2
        --mem=32G --time=6:00:00 --output=logs/%x-%j.out --error=logs/%x-%j.err
        --export="ALL,ROOT=${ROOT},CONFIGS_JSON=${CONFIGS_JSON},IDS_DIR=${IDS_DIR},LOG=${LOG},TRAIN_RUNG=${TRAIN_RUNG},SEARCH_DIR=${HERE}"
        "${HERE}/chain.sh" "${step}" "${ds}")
    echo "sbatch ${args[*]}" >&2
    if [[ "${DRY}" == 1 ]]; then
        NDRY=$((NDRY + 1)); id="dry-${NDRY}"
    else
        id="$(sbatch "${args[@]}")" || { echo "FATAL: sbatch failed for the ${step} job of ${ds}" >&2; exit 1; }
        id="${id%%;*}"
    fi
    echo "$(date '+%F %T') ${step} ${ds} ${id} after ${#IDS[@]} runs" >> "${LOG}"
}

[[ "${DRY}" == 1 ]] || mkdir -p "${IDS_DIR}" logs
mkdir -p "$(dirname "${LOG}")"
HEAD_ID="$(git -C "${HERE}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "== $(date '+%F %T') stage ${STAGE} ${DATASETS}$([[ "${DRY}" == 1 ]] && echo ' DRY RUN'), public ${HEAD_ID}" >> "${LOG}"

for ds in ${DATASETS}; do
    IDS=()
    case "${STAGE}" in
        1)
            LINES="$("${PY}" "${HERE}/make_configs.py" --print-arm-args "${CONFIGS_JSON}" --dataset "${ds}")" \
                || { echo "FATAL: make_configs.py failed" >&2; exit 1; }
            while IFS=$'\t' read -r idx u words; do
                launch "${ds}" "cfg${idx}" "${u}" "${words}"
            done <<< "${LINES}"
            chain next "${ds}"
            ;;
        2)
            MISSING=(); [[ "${ALLOW_MISSING:-0}" == 1 ]] && MISSING=(--allow-missing)
            PICKS="$("${PY}" "${HERE}/select_best.py" top --root "${ROOT}" --configs "${CONFIGS_JSON}" \
                     --dataset "${ds}" "${MISSING[@]}")" \
                || { echo "FATAL: select_best.py top failed for ${ds}" >&2; exit 1; }
            echo "rung 2 picks of ${ds}: $(echo "${PICKS}" | cut -f2 | tr '\n' ' ')" >> "${LOG}"
            for idx in $(echo "${PICKS}" | cut -f2); do
                for seed in ${SEEDS}; do
                    LINE="$("${PY}" "${HERE}/make_configs.py" --print-arm-args "${CONFIGS_JSON}" \
                            --dataset "${ds}" --index "${idx}" --seed "${seed}")" \
                        || { echo "FATAL: make_configs.py failed for index ${idx}" >&2; exit 1; }
                    IFS=$'\t' read -r _ u words <<< "${LINE}"
                    launch "${ds}" "cfg${idx}-seed${seed}" "${u}" "${words}"
                done
            done
            chain after2 "${ds}"
            ;;
        long)
            WJ="${WINNER_JSON:-${IDS_DIR}/winner_${ds}.json}"
            idx="$("${PY}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["winner"])' "${WJ}")" \
                || { echo "FATAL: no winner in ${WJ}" >&2; exit 1; }
            LINE="$("${PY}" "${HERE}/make_configs.py" --print-arm-args "${CONFIGS_JSON}" \
                    --dataset "${ds}" --index "${idx}" --seed "${LONG_SEED}" --epoch "${LONG_EPOCH}")" \
                || { echo "FATAL: make_configs.py failed for index ${idx}" >&2; exit 1; }
            IFS=$'\t' read -r _ u words <<< "${LINE}"
            launch "${ds}" "cfg${idx}-seed${LONG_SEED}" "${u}" "${words}"
            ;;
    esac
done
