#!/usr/bin/env bash
# The hyperparameter search of 2026-11-27, in two stages.
#
# Stage 1: 12 balanced configurations on each dataset, 48 jobs. They vary P,
# U, zero-suppression and its start, the temperature schedule and the
# learning rate, and configs.json holds them (see make_configs.py).
# Stage 2: the two best configurations of each dataset, rerun with the seeds
# 100 and 101, 16 jobs. select_best.py picks the two by the validation loss
# only, never by a test number. Run stage 2 after every job of stage 1 ends.
#
# The jobs use the launcher train_rung.sh, the same launcher that made the
# grid of 2026-10-30, with the same fixed settings: patch 48, the official
# split, EPOCH 3000, A=2, DROPOUT=0, NOISE=0, KEEP_BEST=1 with the
# best-of-val-epoch rule, the native frame rate, and one repeat for each job.
#
# Run from the public root:
#
#   LOG="${TMPDIR}/search-dry.log" DRY_RUN=1 STAGE=1 \
#       bash runs/experiments/search_2026_11_27/submit.sh   # print only
#   STAGE=1 bash runs/experiments/search_2026_11_27/submit.sh   # submit
#   STAGE=2 bash runs/experiments/search_2026_11_27/submit.sh   # submit
#
# Each job gets SEED. In stage 1 it is the index of the configuration, 0 to
# 11. In stage 2 it is 100 or 101. SEED seeds random, numpy and the
# TensorFlow graph (model/train/seeding.py). A rerun on a GPU can still
# differ, and this is not tested.
#
# The time limit of each job is at least twice the longest run of its
# dataset in the grid of 2026-10-30. A job that reaches its limit leaves no
# best_epoch.json, so select_best.py stops on it. The README beside this
# file gives the measured times.
#
# Environment variables, all optional: STAGE (1 or 2, default 1), DRY_RUN
# (1 prints the sbatch lines and runs none), LOG (the job log), ROOT (the
# folder of the runs), CONFIGS_JSON (the configurations).
set -eo pipefail
[ -f model/train/strips.py ] || { echo "FATAL: run from the public root" >&2; exit 2; }

STAGE="${STAGE:-1}"
case "${STAGE}" in
    1|2) ;;
    *) echo "FATAL: STAGE must be 1 or 2, not '${STAGE}'" >&2; exit 2 ;;
esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIGS_JSON="${CONFIGS_JSON:-${HERE}/configs.json}"
ROOT="${ROOT:-out/search-2026-11-27}"
# The log goes beside the other training-job logs, not into the public tree.
# A dry run writes no log unless LOG is set.
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    LOG="${LOG:-/dev/null}"
else
    LOG="${LOG:-workbench/eval/training/2026-11-27-search/submit.log}"
fi
PY=.venv-local/bin/python3
[ -x "${PY}" ] || PY=python3

R=workbench/scripts/train/rung_ids
L=$PWD/workbench/scripts/train/split_lists
EPOCH=3000
FIXED="KEEP_BEST=1 A=2 DROPOUT=0 NOISE=0"

# The time limit of each job. The longest run in the grid of 2026-10-30 took
# 6.18 hours on se, 5.77 on havid, 6.77 on vidvrd and 18.93 on kit3d. The gpu
# partition allows 2 days at most.
T_SE=14:00:00
T_HAVID=12:00:00
T_VIDVRD=14:00:00
T_KIT3D=2-00:00:00

HA=data/video/ha_vid/vidvrd_format/annotations_roles
HF=data/video/ha_vid/vidvrd_format/frames_15fps
KA=data/video/kit_bimanual/vidvrd_format_3d/annotations_roles
KF=data/video/kit_bimanual/vidvrd_format_3d/frames_30fps
VA=data/video/vidvrd/official/annotations
VF=data/video/vidvrd/official/frames_30fps

SE_SPLIT=",SPLIT_VAL_FILE=${L}/se-official-val.txt,SPLIT_TEST_FILE=${L}/se-official-test.txt"
HA_SPLIT=",SPLIT_GROUP=S[0-9]+,SPLIT_VAL=S21,SPLIT_TEST=S04:S19,ANN=${HA},FRAMES=${HF}"
VR_SPLIT=",SPLIT_VAL_FILE=${L}/vidvrd-official-val.txt,SPLIT_TEST_FILE=${L}/vidvrd-official-test.txt,ANN=${VA},FRAMES=${VF}"
KIT_SPLIT=",SPLIT_GROUP=s[0-9]+,SPLIT_VAL=s3,SPLIT_TEST=s4,ANN=${KA},FRAMES=${KF}"

sub () {  # job-name export
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "sbatch --job-name=$1 --export=\"$2\" workbench/scripts/train/train_rung.sh" >&2
        echo "DRY"
    else
        sbatch --parsable --job-name="$1" --export="$2" workbench/scripts/train/train_rung.sh
    fi
}

one () {  # tag dataset stem fps ids time split-export arm-args runs-root label extra-arm-words
    local x="ALL,DATASET=$2,STEM=$3,FPS=$4,PATCH=48,EPOCH=${EPOCH},TIME=$6,SPLIT=clip"
    x+=",REPEATS=1,RUNS_ROOT=$9,IDS_FILE=${R}/$5$7"
    x+=",ARM_ARGS=${FIXED} $8${11:+ ${11}}"
    local id
    id="$(sub "s${STAGE}-$2-${10}" "${x}")"
    echo "$2 $1 ${10} ${id}" | tee -a "${LOG}" >&2
}

job () {  # dataset arm-args label
    local ds="$1" args="$2" label="$3" tag runs
    case "${ds}" in kit3d) tag=fold-s4 ;; *) tag=official ;; esac
    if [[ "${STAGE}" == "1" ]]; then
        runs="${ROOT}/${ds}/${tag}/${label}"
    else
        runs="${ROOT}/stage2/${ds}/${tag}/${label}"
    fi
    case "${ds}" in
        se)     one official se     se-234clips-12fps-mo3-p48          12 se-f6.txt              "${T_SE}"     "${SE_SPLIT}" "${args}" "${runs}" "${label}" ""  ;;
        havid)  one official havid  havid-roles-140clips-15fps-mo3-p48 15 havid-roles.txt        "${T_HAVID}"  "${HA_SPLIT}" "${args}" "${runs}" "${label}" ""  ;;
        vidvrd) one official vidvrd vidvrd-official269-30fps-mo3-p48   30 vidvrd-official269.txt "${T_VIDVRD}" "${VR_SPLIT}" "${args}" "${runs}" "${label}" "MEM=96G CPUS=4" ;;
        kit3d)  one fold-s4  kit3d  kit3d-roles199-30fps-mo3-p48       30 kit3d-roles-takes0-9.txt "${T_KIT3D}" "${KIT_SPLIT}" "${args}" "${runs}" "${label}" "MEM=96G CPUS=4" ;;
        *) echo "FATAL: unknown dataset ${ds}" >&2; exit 1 ;;
    esac
}

[ -f "${CONFIGS_JSON}" ] || { echo "FATAL: no configs.json at ${CONFIGS_JSON}" >&2; exit 2; }

# Read every list into a variable first. A failure inside a process
# substitution would not stop the script, so it would submit nothing and
# still exit 0.
if [[ "${STAGE}" == "1" ]]; then
    ARMS="$("${PY}" "${HERE}/make_configs.py" --print-arm-args "${CONFIGS_JSON}")" \
        || { echo "FATAL: make_configs.py failed on ${CONFIGS_JSON}" >&2; exit 1; }
    [ -n "${ARMS}" ] || { echo "FATAL: no configuration in ${CONFIGS_JSON}" >&2; exit 1; }
else
    PICKS="$("${PY}" "${HERE}/select_best.py" top --root "${ROOT}" --configs "${CONFIGS_JSON}")" \
        || { echo "FATAL: select_best.py failed, so stage 1 is not complete" >&2; exit 1; }
    [ -n "${PICKS}" ] || { echo "FATAL: select_best.py picked nothing" >&2; exit 1; }
    SEEDS="$("${PY}" -c 'import json, sys; print(" ".join(str(s) for s in json.load(open(sys.argv[1]))["stage2_seeds"]))' "${CONFIGS_JSON}")" \
        || { echo "FATAL: no stage2_seeds in ${CONFIGS_JSON}" >&2; exit 1; }
fi

HEAD_ID="$(git -C "${HERE}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
DRY_TAG=""
[[ "${DRY_RUN:-0}" == "1" ]] && DRY_TAG=" DRY RUN"
mkdir -p "$(dirname "${LOG}")"
echo "== $(date '+%F %T') stage ${STAGE}${DRY_TAG}, public ${HEAD_ID}" >> "${LOG}"

if [[ "${STAGE}" == "1" ]]; then
    while IFS=$'\t' read -r idx args; do
        for ds in se havid vidvrd kit3d; do
            job "${ds}" "${args}" "cfg${idx}"
        done
    done <<< "${ARMS}"
else
    echo "stage 2 picks (dataset, index): $(echo "${PICKS}" | tr '\t\n' ' :')" >> "${LOG}"
    while IFS=$'\t' read -r ds idx; do
        for seed in ${SEEDS}; do
            args="$("${PY}" "${HERE}/make_configs.py" --print-arm-args "${CONFIGS_JSON}" \
                    --index "${idx}" --seed "${seed}" | cut -f2)" \
                || { echo "FATAL: make_configs.py failed for index ${idx}" >&2; exit 1; }
            job "${ds}" "${args}" "cfg${idx}-seed${seed}"
        done
    done <<< "${PICKS}"
fi
