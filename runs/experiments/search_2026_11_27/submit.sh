#!/usr/bin/env bash
# The hyperparameter search of 2026-11-27: P, U, zero-suppression, the
# temperature schedule and the learning rate, 12 configurations on each
# dataset, drawn by make_configs.py. This reuses the launcher of
# workbench/scripts/train/grid_2026_10_30.sh, the same fixed settings,
# the official split and EPOCH 3000.
#
# Design: workbench/notes/plans/2026-10-30-evaluation-design.md, section 5b.
# Brief: workbench/.superpowers/sdd/2026-11-27-evaluation-finish-plan/task-G-brief.md.
# Cost table and the dry run output: README.md beside this file.
#
# Run from the public root:
#
#   DRY_RUN=1 bash runs/experiments/search_2026_11_27/submit.sh   # print only
#   bash runs/experiments/search_2026_11_27/submit.sh             # submit
#
# Held fixed, as grid_2026_10_30.sh: patch 48, the official split,
# EPOCH 3000, A=2, DROPOUT=0, NOISE=0, KEEP_BEST=1, the best-of-val-epoch
# rule, the native frame rate, one repeat per configuration. Varied: P,
# U, zero-suppression and its start, the temperature schedule and the
# learning rate, read from configs.json. Each run gets SEED set to its
# configuration index (0 to 11), so a rerun of one index gives the same
# weights (model/train/seeding.py). The choice of the best configuration
# uses the validation loss only, never a test number.
set -eo pipefail
[ -f model/train/strips.py ] || { echo "FATAL: run from the public root" >&2; exit 2; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIGS_JSON="${HERE}/configs.json"
# The log goes into workbench/eval, beside the other training-job logs
# (workbench/notes/thesis/TRAINING-RUNS.md, "The must grid, 2026-10-30"),
# not into the public runs/ tree.
LOG="${LOG:-workbench/eval/training/2026-11-27-search/submit.log}"
mkdir -p "$(dirname "${LOG}")"
PY=.venv-local/bin/python3
[ -x "${PY}" ] || PY=python3

R=workbench/scripts/train/rung_ids
L=$PWD/workbench/scripts/train/split_lists
ROOT=out/search-2026-11-27
EPOCH=3000
FIXED="KEEP_BEST=1 A=2 DROPOUT=0 NOISE=0"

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

one () {  # tag dataset stem fps ids time split-export arm-args index extra-arm-words
    local x="ALL,DATASET=$2,STEM=$3,FPS=$4,PATCH=48,EPOCH=${EPOCH},TIME=$6,SPLIT=clip"
    x+=",REPEATS=1,RUNS_ROOT=${ROOT}/$2/$1/cfg$9,IDS_FILE=${R}/$5$7"
    x+=",ARM_ARGS=${FIXED} $8${10:+ ${10}}"
    local id
    id="$(sub "s-$2-cfg$9" "${x}")"
    echo "$2 $1 cfg$9 ${id}" | tee -a "${LOG}" >&2
}

[ -f "${CONFIGS_JSON}" ] || { echo "FATAL: no configs.json at ${CONFIGS_JSON}" >&2; exit 2; }

while IFS=$'\t' read -r idx args; do
    [[ -n "${idx}" ]] || continue
    one official se     se-234clips-12fps-mo3-p48          12 se-f6.txt             16:00:00   "${SE_SPLIT}" "${args}" "${idx}" ""                 >/dev/null
    one official havid  havid-roles-140clips-15fps-mo3-p48 15 havid-roles.txt       16:00:00   "${HA_SPLIT}" "${args}" "${idx}" ""                 >/dev/null
    one official vidvrd vidvrd-official269-30fps-mo3-p48    30 vidvrd-official269.txt 1-12:00:00 "${VR_SPLIT}" "${args}" "${idx}" "MEM=96G CPUS=4" >/dev/null
    one fold-s4  kit3d  kit3d-roles199-30fps-mo3-p48        30 kit3d-roles-takes0-9.txt 1-12:00:00 "${KIT_SPLIT}" "${args}" "${idx}" "MEM=96G CPUS=4" >/dev/null
done < <("${PY}" "${HERE}/make_configs.py" --print-arm-args "${CONFIGS_JSON}")
