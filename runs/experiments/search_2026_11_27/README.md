# The hyperparameter search of 2026-11-27

The supervisors ask for hyperparameter tuning and a grid or Optuna search
on FOSAE. Optuna is not installed (measured 2026-11-27:
`.venv-local/bin/python -c "import optuna"` raises `ModuleNotFoundError`).
This search uses the grid and random search style of
`model/train/hyperparameters.py`, drawn by `make_configs.py`, and runs on
the launcher and the official splits of
`workbench/scripts/train/grid_2026_10_30.sh`.

This folder does not submit anything by itself. `submit.sh` only
submits when an author runs it without `DRY_RUN=1`.

## Files

- `make_configs.py` draws 12 configurations from the grid with one
  seed, and prints the `ARM_ARGS` words that `submit.sh` reads.
- `configs.json` holds the 12 drawn configurations. The seed of the
  draw is 0, recorded at the top of the file. A fresh draw with the
  same seed gives the same file (`tests/test_search_2026_11_27.py`).
- `submit.sh` submits one launcher job per dataset and configuration,
  48 jobs in total. `DRY_RUN=1` prints the `sbatch` command instead of
  running it.

## The grid

The full grid holds 3 x 3 x 2 x 2 x 2 = 72 points.

| knob | values |
|---|---|
| P | 10, 20, 40 |
| U | 20, 40, 80 |
| zero-suppression | 0, or 0.1 from one third of the epochs |
| temperature schedule | 1 to 0.7, or 5 to 0.5 |
| learning rate | 0.001, 0.0003 |

`make_configs.py` draws 12 of the 72 points with seed 0. Every dataset
trains the same 12 points, so the 12 compare across datasets. Each run
gets `SEED` set to its draw index, 0 to 11, so a rerun of one index
gives the same weights (`model/train/seeding.py`).

## What stays fixed

As `workbench/scripts/train/grid_2026_10_30.sh`: patch 48, the official
split of each dataset, `EPOCH=3000`, `A=2`, `DROPOUT=0`, `NOISE=0`,
`KEEP_BEST=1` with the best-of-val-epoch rule, the native frame rate,
and one training repeat per configuration.

## Datasets

| dataset | split | stem |
|---|---|---|
| se | official | se-234clips-12fps-mo3-p48 |
| havid | official | havid-roles-140clips-15fps-mo3-p48 |
| vidvrd | official | vidvrd-official269-30fps-mo3-p48 |
| kit3d | fold s4, val s3 | kit3d-roles199-30fps-mo3-p48 |

All four npz files already exist on disk (measured 2026-11-27,
`ls data/npz/video/vidvrd/overfit/`), so `submit.sh` bakes nothing new.

## The choice of the best configuration

The choice uses the validation loss only, never a test number. Each run
writes its validation curve to `training_history.csv` and its best
epoch to `best_epoch.json`, in its own `RUNS_ROOT`.

## The dry run

`DRY_RUN=1 bash runs/experiments/search_2026_11_27/submit.sh`, run from
the public root on 2026-11-27, printed 48 `sbatch` command lines and 48
`DRY` markers, one pair per dataset and configuration. No job was
submitted. The full output sits in `task-G-report.md` beside the brief.
The first line:

    sbatch --job-name=s-se-cfg0 --export="ALL,DATASET=se,STEM=se-234clips-12fps-mo3-p48,FPS=12,PATCH=48,EPOCH=3000,TIME=16:00:00,SPLIT=clip,REPEATS=1,RUNS_ROOT=out/search-2026-11-27/se/official/cfg0,IDS_FILE=workbench/scripts/train/rung_ids/se-f6.txt,SPLIT_VAL_FILE=.../se-official-val.txt,SPLIT_TEST_FILE=.../se-official-test.txt,ARM_ARGS=KEEP_BEST=1 A=2 DROPOUT=0 NOISE=0 P=40 U=20 LR=0.0003 ZEROSUPPRESS=0.0 KEEP_BEST_FROM=0 MAX_TEMPERATURE=1.0 MIN_TEMPERATURE=0.7 SEED=0" workbench/scripts/train/train_rung.sh

This repository never runs `sbatch` outside a proposal that the author
approves.

## The cost estimate

`sacct -j <ids> -X -o JobID,Elapsed,MaxRSS,State,AllocTRES` on the
must-grid job ids of `workbench/notes/thesis/TRAINING-RUNS.md`, section
"The must grid, 2026-10-30" (measured 2026-11-27):

| job id | what it is | elapsed | state |
|---|---|---|---|
| 50346963 to 50346994 (19 ids) | the must-grid launcher jobs: bake, then submit | 16 to 29 seconds, except the VidVRD zs0 launcher 50346967 at 6:16 | COMPLETED |
| 50346742 | the smoke launcher (2-epoch SE) | 16 seconds | COMPLETED |
| 50347204 | the smoke training job (2-epoch SE) | 5:34 | COMPLETED |
| 50350480 | VidVRD zsD0.1 rep1, 3,000 epochs, official split | 3:33:56 | COMPLETED |
| 50350485 | VidVRD zsD0.1 rep2, 3,000 epochs, official split | 6:08:28 | COMPLETED |

The launcher jobs only bake and submit, so their elapsed time is not a
training cost. Every npz this search needs already exists on disk, so
`submit.sh` bakes nothing. The smoke job trains 2 epochs only, so it
does not scale to `EPOCH=3000` by a simple multiple.

**Only VidVRD has a measured, full 3,000-epoch training job under the
must grid.** `workbench/notes/thesis/TRAINING-RUNS.md` states, in the
section "Memory of the VidVRD end step": "Only the two VidVRD zsD0.1
repeats above have a result on disk. The rest of this section records
the launch only." Its two repeats measure 3.57 and 6.14 hours.

For se, havid and kit3d, this README has no measured 3,000-epoch
training job id to query. The nearest reference is the cost table of
the learnability grid of 2026-10-09, in the same file, also measured at
E=3000. `git blame` shows that this table was written 2026-10-30 and
not touched since:

| dataset | elapsed range (h), 2026-10-09 grid |
|---|---|
| SE | 3.7 to 7.3 |
| HA-ViD | 3.3 to 6.2 |
| KIT | 8.7 to 17.2 |
| VidVRD | 3.3 to 5.9 |

This range agrees with the must-grid VidVRD measurement, 3.57 to 6.14
hours, so the table is a reasonable guide for the other three datasets.
Strength: `inferred`, from a different grid at the same epoch count,
not `measured` here. P and U vary across this search and may change
the time of one run. This estimate does not account for that.
Strength of that part: `guess`.

Using the high end of the table for se, havid and kit3d, and the
measured high end for VidVRD, 12 runs per dataset:

| dataset | per run (h), low to high | 12 runs (h), low to high |
|---|---|---|
| se | 3.7 to 7.3 | 44.4 to 87.6 |
| havid | 3.3 to 6.2 | 39.6 to 74.4 |
| vidvrd | 3.57 to 6.14 (measured) | 42.8 to 73.7 |
| kit3d | 8.7 to 17.2 | 104.4 to 206.4 |
| total, 48 runs | | 231.2 to 442.1 |

This total is GPU-hours, the sum across 48 independent jobs. Slurm runs
jobs on separate GPUs when they are free. The wall-clock time to finish
the whole search is therefore less than this sum, and it depends on
the partition's free capacity at submit time.

`submit.sh` keeps the `TIME` budget of `grid_2026_10_30.sh`: `16:00:00`
for se and havid, `1-12:00:00` for vidvrd and kit3d. Every high-end
estimate above sits under its budget, with a margin of at least 2
times.

## To submit for real

Ask the author first. Then run, from the public root:

    bash runs/experiments/search_2026_11_27/submit.sh

The job ids go to `workbench/eval/training/2026-11-27-search/submit.log`.
