#!/usr/bin/env bash
# Score one source of one dataset: triplet mAP and ivt (the pair AP, per
# clip and pooled, with the route jaccard_1to1). The job has one array task
# for each source. Use it for the sources of the relation tables: the three
# repeats, the random source with seeds 0 to 4, and the two ground-truth
# sources with seeds 0 to 4. evaluate.sbatch scores fewer sources in one job.
#
#   sbatch --array=0-17 --export=ALL,DS=se,OUT=workbench/eval/pipeline/<date> \
#       runs/eval/score_sources.sbatch
#
# Inputs:
#   DS    se, havid, vidvrd or kit
#   OUT   the output folder of evaluate.sbatch (OUT/DS/runs.txt and
#         OUT/DS/sources/oracle.npz must exist)
# Optional:
#   SOURCES_LIST  the source tokens, one for each array index. The default
#     is "rep1 rep2 rep3 random0 random1 random2 random3 random4 gt_values0
#     gt_values1 gt_values2 gt_values3 gt_values4 gt_objects0 gt_objects1
#     gt_objects2 gt_objects3 gt_objects4".
#   STEPS  the steps to run for each token (default "triplet ivt")
#
# Token to output folder: rep<r> goes to triplet/rep<r>. random0 goes to
# triplet/random, the old name. random<s> with s 1 or more goes to
# triplet/random_seed<s>. gt_values<s> goes to triplet/gt_values_seed<s>.
# gt_objects<s> goes to triplet/gt_objects_seed<s>.
#
# Token to inputs: rep<r> scores the export and run of line r of runs.txt.
# random<s> uses OUT/DS/sources/random_seed<s>.npz. When that file is absent,
# the job makes it from the export of rep1 with metrics/sources.py. It scores
# the file with --export and the run of rep1.
# gt_values<s> and gt_objects<s> use OUT/DS/sources/<token>.npz. When that file
# is absent, the job makes it from the oracle export with metrics/sources.py.
# It scores the file with --fact-export, together with --export and --run of
# rep1. The options --export and --run are necessary, because dataset_spec in
# metrics/triplet_eval.py stops when it gets a run without an export. The
# metrics file of such a folder holds the rows of rep1 and the key `fact`
# of the token.
#
# Before the job writes into an existing output folder, it moves the old
# files of that folder into <folder>/2026-11-01/ with mv. It moves nothing
# when <folder>/2026-11-01/ already exists.
#
# Each step writes its own log and runs even when the other step of the
# same token fails. The array task fails when any step fails.
#
# Why this time limit: one source of KIT took 3 h 46 min for the ivt step
# before task B. Task B makes the ivt step about 2.25 times longer (derived
# by its reviewer), so about 8.5 h. 16 h gives a margin of nearly 2.
#SBATCH --job-name=score-sources
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f metrics/triplet_eval.py ]] || { echo "FATAL: submit from the public root" >&2; exit 2; }
[[ -n "${DS:-}" && -n "${OUT:-}" ]] || { echo "FATAL: set DS and OUT" >&2; exit 2; }
export TMPDIR="${PWD}/.claude/tmp" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${PWD}/.claude/tmp/mpl"
PY=.venv-local/bin/python
OUT="${OUT}/${DS}"
ORACLE="${OUT}/sources/oracle.npz"
[[ -f "${OUT}/runs.txt" && -f "${ORACLE}" ]] || {
    echo "FATAL: no runs.txt or oracle source in ${OUT}, run evaluate.sbatch first" >&2
    exit 2
}
mkdir -p "${OUT}/sources"
mapfile -t RUNS < "${OUT}/runs.txt"
FIRST="${RUNS[0]}"
E1="${FIRST}/planner_export.npz"

DEFAULT_SOURCES="rep1 rep2 rep3 random0 random1 random2 random3 random4 \
gt_values0 gt_values1 gt_values2 gt_values3 gt_values4 \
gt_objects0 gt_objects1 gt_objects2 gt_objects3 gt_objects4"
read -r -a SOURCES <<< "${SOURCES_LIST:-${DEFAULT_SOURCES}}"
read -r -a STEP_LIST <<< "${STEPS:-triplet ivt}"
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
token="${SOURCES[$i]}"
[[ -n "${token}" ]] || { echo "FATAL: no token at array index ${i}" >&2; exit 2; }

# Token -> output folder, run, and the arguments that name the scored file.
case "${token}" in
    rep[0-9]*)
        r="${token#rep}"
        run="${RUNS[$((r - 1))]}"
        folder="rep${r}"
        score_args=(--export "${run}/planner_export.npz" --run "${run}")
        ;;
    random[0-9]*)
        s="${token#random}"
        export_file="${OUT}/sources/random_seed${s}.npz"
        [[ -f "${export_file}" ]] || \
            ${PY} metrics/sources.py "${E1}" "${export_file}" --source random --seed "${s}"
        if [[ "${s}" == 0 ]]; then folder="random"; else folder="random_seed${s}"; fi
        score_args=(--export "${export_file}" --run "${FIRST}")
        ;;
    gt_values[0-9]*)
        s="${token#gt_values}"
        export_file="${OUT}/sources/${token}.npz"
        [[ -f "${export_file}" ]] || \
            ${PY} metrics/sources.py "${ORACLE}" "${export_file}" --source gt_values --seed "${s}"
        folder="gt_values_seed${s}"
        score_args=(--export "${E1}" --run "${FIRST}" --fact-export "${export_file}")
        ;;
    gt_objects[0-9]*)
        s="${token#gt_objects}"
        export_file="${OUT}/sources/${token}.npz"
        [[ -f "${export_file}" ]] || \
            ${PY} metrics/sources.py "${ORACLE}" "${export_file}" --source gt_objects --seed "${s}"
        folder="gt_objects_seed${s}"
        score_args=(--export "${E1}" --run "${FIRST}" --fact-export "${export_file}")
        ;;
    *)
        echo "FATAL: unknown source token ${token}" >&2
        exit 2
        ;;
esac
dest="${OUT}/triplet/${folder}"
echo "== ${DS} ${token} -> ${dest} $(date +%T), job ${SLURM_JOB_ID:-none} task ${i}"

# Move the old files of dest aside once, before the job writes into it.
archive_old() {
    local d=$1 f
    [[ -d "${d}" && ! -d "${d}/2026-11-01" ]] || return 0
    mkdir -p "${d}/2026-11-01"
    for f in "${d}"/*; do
        [[ -e "${f}" ]] || continue
        [[ "$(basename "${f}")" == "2026-11-01" ]] && continue
        mv "${f}" "${d}/2026-11-01/"
    done
}
archive_old "${dest}"
mkdir -p "${dest}"

# Each step writes its own log, and a failed step does not stop the other.
step() {
    local name=$1; shift
    if "$@" > "${OUT}/log_${name}.txt" 2>&1; then echo "ok ${name} $(date +%T)"
    else echo "FAILED ${name}, see ${OUT}/log_${name}.txt"; return 1; fi
}

rc=0
for step_name in "${STEP_LIST[@]}"; do
    case "${step_name}" in
        triplet) prog=metrics/triplet_eval.py ;;
        ivt) prog=metrics/ivt_eval.py ;;
        *) echo "FATAL: unknown step ${step_name}" >&2; exit 2 ;;
    esac
    step "${step_name}_${token}" ${PY} "${prog}" --dataset "${DS}" \
        "${score_args[@]}" --out "${dest}" || rc=1
done
echo "== ${DS} ${token} done $(date +%T), rc ${rc}"
exit "${rc}"
