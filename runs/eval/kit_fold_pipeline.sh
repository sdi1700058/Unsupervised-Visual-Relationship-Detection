#!/usr/bin/env bash
# Submit the evaluation pipeline of the other KIT folds. This script is not a
# job. Run it once from the public root, on a login node: it only submits jobs.
#
#   runs/eval/kit_fold_pipeline.sh
#
# The folds are s2, s3, s5 and s6 of the zs0 runs in out/grid-2026-10-30.
# The fold s4 is in out/learnability/zs0. For each fold, the script writes
# OUT/kit-fold-<f>/kit/runs.txt from the three runs of the fold. Then it
# submits five jobs with the dependencies below. Each job uses
# OUT/kit-fold-<f> as its OUT, and DS=kit.
#   1. evaluate.sbatch with RUN_LIST and SCORING=0: the oracle source, the
#      random source with seed 0, and successor prediction.
#   2. After 1: a short job with planner/tasks.py that makes the shared task
#      file OUT/kit-fold-<f>/kit/tasks_kit.json (the oracle of the fold, seed 0).
#   3. After 2: plan_runs_by_rule.sbatch for the sources rep1 rep2 rep3 oracle
#      random, with TASKS set to the task file.
#   4. After 1: score_sources.sbatch for the 18 sources of its default list.
#      This job does not need the plans, so it runs beside jobs 2 and 3.
#   5. After 3 and 4: finish.sbatch.
# A dependency is afterok. When one job fails, the jobs after it stay pending
# with DependencyNeverSatisfied. Cancel them with scancel, then submit again.
#
# When the submission stops part way, the folds before the failed fold are
# submitted completely. The failed fold has some jobs. Use the job ids in LOG
# and cancel the jobs of the failed fold with scancel. Then move
# OUT/kit-fold-<f>/kit/runs.txt of the failed fold away with mv. Run the script
# again with FOLDS set to the failed fold and the folds after it. Do not run it
# again with the folds that are submitted: the script stops on their runs.txt.
#
# Optional inputs: OUT (default workbench/eval/pipeline/2026-11-29-kit-folds),
# LOG (default OUT/submit.log) and FOLDS (default "s2 s3 s5 s6").
# The script checks every fold before it submits anything. It stops when a
# fold has not three runs with planner_export.npz, or when OUT/kit-fold-<f>/kit/
# runs.txt exists already. The job ids go to LOG.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${OUT:-workbench/eval/pipeline/2026-11-29-kit-folds}"
LOG="${LOG:-${OUT}/submit.log}"
read -r -a FOLDS <<< "${FOLDS:-s2 s3 s5 s6}"
GRID=out/grid-2026-10-30/zs0
STEM=kit3d-roles199
PLANS=plans_10m_shared
# The rules of KIT in workbench/scripts/experiments/2026-11-26-plan-runs.sh.
RULES="S3_action S4_relation S7_atomic general_k2 general_k4 general_k7 general_k14"
PLAN_SOURCES="rep1 rep2 rep3 oracle random"
# The default list of score_sources.sbatch.
SCORE_SOURCES="rep1 rep2 rep3 random0 random1 random2 random3 random4 \
gt_values0 gt_values1 gt_values2 gt_values3 gt_values4 \
gt_objects0 gt_objects1 gt_objects2 gt_objects3 gt_objects4"

# Check every fold first. RUNS_OF holds the run folders of a fold.
declare -A RUNS_OF
for f in "${FOLDS[@]}"; do
    # The glob sorts the runs: rep1, rep2, rep3.
    mapfile -t runs < <(ls -d "${GRID}/fold-${f}"/rep*/video/vidvrd/*"${STEM}"* 2>/dev/null || true)
    [[ "${#runs[@]}" -eq 3 ]] || { echo "FATAL: fold ${f} has ${#runs[@]} runs, not 3" >&2; exit 2; }
    for run in "${runs[@]}"; do
        [[ -f "${run}/planner_export.npz" ]] || { echo "FATAL: no export in ${run}" >&2; exit 2; }
    done
    [[ ! -e "${OUT}/kit-fold-${f}/kit/runs.txt" ]] || {
        echo "FATAL: ${OUT}/kit-fold-${f}/kit/runs.txt exists, the fold is submitted already" >&2; exit 2; }
    RUNS_OF[$f]="${runs[*]}"
done

mkdir -p "${OUT}"
echo "== $(date '+%F %T') public $(git rev-parse --short HEAD), the KIT folds ${FOLDS[*]}" >> "${LOG}"
read -r -a plan_sources <<< "${PLAN_SOURCES}"; read -r -a rules <<< "${RULES}"
read -r -a score_sources <<< "${SCORE_SOURCES}"
plan_last=$(( ${#plan_sources[@]} * ${#rules[@]} - 1 ))
score_last=$(( ${#score_sources[@]} - 1 ))

for f in "${FOLDS[@]}"; do
    fold_out="${OUT}/kit-fold-${f}"
    read -r -a runs <<< "${RUNS_OF[$f]}"
    mkdir -p "${fold_out}/kit"
    printf '%s\n' "${runs[@]}" > "${fold_out}/kit/runs.txt"
    tasks="${fold_out}/kit/tasks_kit.json"
    first="${runs[0]}"

    # RUN_LIST takes the place of the KIT branch of evaluate.sbatch, which reads out/learnability.
    ev=$(sbatch --parsable --job-name="eval-kit-fold-${f}" \
        --export=ALL,DS=kit,OUT="${fold_out}",RUN_LIST="${fold_out}/kit/runs.txt",SCORING=0 \
        runs/eval/evaluate.sbatch)
    echo "eval kit fold ${f} (runs ${fold_out}/kit/runs.txt): ${ev}" | tee -a "${LOG}"

    tk=$(sbatch --parsable --dependency="afterok:${ev}" --job-name="tasks-kit-fold-${f}" \
        --time=1:00:00 --mem=16G --cpus-per-task=1 \
        --output=logs/%x-%j.out --error=logs/%x-%j.err \
        --wrap="export TMPDIR=\${PWD}/.claude/tmp PYTHONDONTWRITEBYTECODE=1; .venv-local/bin/python -m planner.tasks --dataset kit --export ${first}/planner_export.npz --run ${first} --oracle ${fold_out}/kit/sources/oracle.npz --out ${tasks} --seed 0")
    echo "tasks kit fold ${f} (${tasks}, after ${ev}): ${tk}" | tee -a "${LOG}"

    pl=$(sbatch --parsable --dependency="afterok:${tk}" --time=6:00:00 --array=0-${plan_last} \
        --job-name="plan-kit-fold-${f}" \
        --export=ALL,DS=kit,OUT="${fold_out}",RULES="${RULES}",SOURCES_LIST="${PLAN_SOURCES}",TASKS="${tasks}",PLANS="${PLANS}" \
        runs/eval/plan_runs_by_rule.sbatch)
    echo "plan kit fold ${f} sources [${PLAN_SOURCES}] rules [${RULES}] array 0-${plan_last}, ${PLANS} (after ${tk}): ${pl}" | tee -a "${LOG}"

    sc=$(sbatch --parsable --dependency="afterok:${ev}" --array=0-${score_last} \
        --job-name="score-kit-fold-${f}" \
        --export=ALL,DS=kit,OUT="${fold_out}",SOURCES_LIST="${SCORE_SOURCES}" \
        runs/eval/score_sources.sbatch)
    echo "score kit fold ${f} sources [${SCORE_SOURCES}] array 0-${score_last} (after ${ev}): ${sc}" | tee -a "${LOG}"

    fin=$(sbatch --parsable --dependency="afterok:${pl}:${sc}" --job-name="finish-kit-fold-${f}" \
        --export=ALL,OUT="${fold_out}",PLANS="${PLANS}" \
        runs/eval/finish.sbatch)
    echo "finish kit fold ${f} ${PLANS} (after ${pl} and ${sc}): ${fin}" | tee -a "${LOG}"
done
