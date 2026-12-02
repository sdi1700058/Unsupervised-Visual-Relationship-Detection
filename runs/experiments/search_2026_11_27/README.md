# The hyperparameter search of 2026-11-27

The supervisors ask for hyperparameter tuning and a grid or Optuna search
on FOSAE. Optuna is not installed. The command
`.venv-local/bin/python -c "import optuna"` raises `ModuleNotFoundError`
(measured 2026-11-27). This search draws a balanced set of 12
configurations from a grid, and it runs in two stages.

`submit.sh` calls the launcher `workbench/scripts/train/train_rung.sh`.
That launcher made the grid in `out/grid-2026-10-30`. This folder does
not submit anything by itself. A job goes out only when someone runs
`submit.sh` without `DRY_RUN=1`.

## Files

- `make_configs.py` draws the 12 configurations with one seed. It also
  prints the `ARM_ARGS` words that `submit.sh` reads.
- `configs.json` holds the 12 configurations. The seed of the draw is 0,
  and the file records it. A fresh draw with the same seed gives the same
  file (`tests/test_search_2026_11_27.py`).
- `select_best.py` chooses the best configurations. It reads the
  validation loss only.
- `submit.sh` submits the jobs of one stage. `DRY_RUN=1` prints the
  `sbatch` commands and runs none.

## The grid and the 12 configurations

The full grid holds 3 x 3 x 2 x 2 x 2 = 72 points.

| knob | values |
|---|---|
| P | 10, 20, 40 |
| U | 20, 40, 80 |
| zero-suppression | 0, or 0.1 from one third of the epochs |
| temperature schedule | 1 to 0.7, or 5 to 0.5 |
| learning rate | 0.001, 0.0003 |

`make_configs.py` draws 12 of the 72 points, and the seed 0 fixes their
order. The draw is balanced:

- P and U take each of their three values in 4 configurations.
- Zero-suppression, the temperature schedule and the learning rate take
  each of their two values in 6 configurations.
- Every pair of these three knobs fills its four cells with 3
  configurations each, so no two knobs lock together. All eight corners
  of the three knobs run.
- A level of P or U never holds one value of a two-valued knob only.
  A pair of P and U holds 2 configurations at most.
- Index 0 is the anchor: P 20, U 40, learning rate 0.001,
  zero-suppression 0 and temperature 1 to 0.7. It is the zs0 arm of the
  grid of 2026-10-30.

`tests/test_search_2026_11_27.py` checks all of this for ten seeds.

| index | P | U | zero-suppression | temperature | learning rate |
|---|---|---|---|---|---|
| 0 (anchor) | 20 | 40 | 0 | 1 to 0.7 | 0.001 |
| 1 | 20 | 20 | 0 | 1 to 0.7 | 0.0003 |
| 2 | 10 | 20 | 0.1 from epoch 1000 | 5 to 0.5 | 0.001 |
| 3 | 40 | 40 | 0.1 from epoch 1000 | 5 to 0.5 | 0.001 |
| 4 | 10 | 80 | 0.1 from epoch 1000 | 1 to 0.7 | 0.001 |
| 5 | 20 | 80 | 0.1 from epoch 1000 | 5 to 0.5 | 0.0003 |
| 6 | 40 | 20 | 0 | 5 to 0.5 | 0.001 |
| 7 | 20 | 40 | 0 | 5 to 0.5 | 0.0003 |
| 8 | 10 | 40 | 0.1 from epoch 1000 | 1 to 0.7 | 0.0003 |
| 9 | 40 | 80 | 0 | 5 to 0.5 | 0.0003 |
| 10 | 10 | 20 | 0 | 1 to 0.7 | 0.001 |
| 11 | 40 | 80 | 0.1 from epoch 1000 | 1 to 0.7 | 0.0003 |

## What stays fixed

The fixed settings are those of the grid of 2026-10-30:

- Patch 48, the official split of each dataset, and `EPOCH=3000`.
- `A=2`, `DROPOUT=0` and `NOISE=0`.
- `KEEP_BEST=1` with the best-of-val-epoch rule.
- The native frame rate, and one repeat for each job.

The datasets are se, havid, vidvrd and kit3d. The kit3d runs use the
fold s4 with the val fold s3.

All four npz files already exist on disk (measured 2026-11-27 with
`ls data/npz/video/vidvrd/overfit/`), so the jobs bake nothing new.

## The two stages

**Stage 1.** Each dataset trains the 12 configurations, 48 jobs in total.
Each job gets `SEED` set to the index of its configuration, 0 to 11.
`SEED` seeds `random`, numpy and the TensorFlow graph
(`model/train/seeding.py`). A rerun on a GPU can still differ, and this is
not tested.

**Stage 2.** Each dataset reruns its two best configurations with `SEED`
100 and 101, so 4 jobs for each dataset and 16 jobs in total. The choice
of the two uses one key: `best_val_BCE` in `best_epoch.json` of each
stage-1 run. `select_best.py` never opens `test_metrics.json`, so no test
number enters the choice (`tests/test_select_best.py` checks this with a
`test_metrics.json` that is not valid JSON).

**The winner.** The winner of a dataset has the lowest mean of
`best_val_BCE` over three runs. The three runs are the run of stage 1 and
the two reruns. The command `select_best.py winner` prints the values, the
means and the winner as JSON. Name a winner only after stage 2 ends.

The two zero-suppression values count the best epoch from epoch 0 and
from epoch 1000 (`KEEP_BEST_FROM`). The grid of 2026-10-30 does the same,
and the search keeps it. A configuration of the search therefore chooses
its best epoch from a different range, depending on its zero-suppression.

A job that reaches its time limit leaves no `best_epoch.json`. The
training stops with the signal exception. Then `nn_task` saves the last
weights (`model/train/hyperparameters.py`). The restore of the best
weights does not run (`model/model.py`, after the epoch loop). This comes
from reading the code and is not tested.

`select_best.py` stops with a status of 1 on such a run, and it does not
skip it. The option `top --allow-missing` ranks the runs that exist.

## Commands

Run each stage once, from the public root. A dry run prints the jobs and
submits none:

    LOG="${TMPDIR}/search-dry.log" DRY_RUN=1 STAGE=1 \
        bash runs/experiments/search_2026_11_27/submit.sh

Ask the author before a real run. A real run writes the job ids to the
file that `LOG` names. The file starts with a header line of the date, the
stage and the git commit:

    STAGE=1 bash runs/experiments/search_2026_11_27/submit.sh

When every job of stage 1 ends, check the choice, then submit stage 2:

    python3 runs/experiments/search_2026_11_27/select_best.py top \
        --root out/search-2026-11-27 \
        --configs runs/experiments/search_2026_11_27/configs.json
    STAGE=2 bash runs/experiments/search_2026_11_27/submit.sh

When every job of stage 2 ends, name the winners:

    python3 runs/experiments/search_2026_11_27/select_best.py winner \
        --root out/search-2026-11-27 \
        --configs runs/experiments/search_2026_11_27/configs.json

`tests/test_search_submit.py` runs `submit.sh` by dry run, with a fake
`sbatch`, for both stages. It checks the job count, the seeds, the time
limits and the folders of the runs.

## The cost estimate

The grid of 2026-10-30 holds 57 runs, and every one of them wrote
`test_metrics.json` (measured 2026-12-02 in `out/grid-2026-10-30`). Each
run writes `baseline.json` before it trains and `test_metrics.json` after
the test scoring. The difference of the two modification times is the time
of the run, without the start of the job. Strength: `derived`.

Two of the 57 runs also have a Slurm elapsed time: 3.57 and 6.14 hours.
Their modification times give 3.49 and 6.05 hours. The values from the
modification times are 0.08 and 0.09 hours lower, and this is the start
of the job. Two runs are a small check.

| dataset | runs | min (h) | median (h) | max (h) |
|---|---|---|---|---|
| se | 12 | 3.22 | 5.42 | 6.18 |
| havid | 12 | 2.74 | 3.24 | 5.77 |
| vidvrd | 12 | 3.49 | 3.69 | 6.77 |
| kit3d, five folds | 21 | 8.28 | 10.96 | 18.93 |
| kit3d, fold s4 only | 9 | 8.44 | 15.93 | 18.12 |

The grid used P 20, U 40 and the learning rate 0.001 in every run. This
search varies P up to 40 and U up to 80. That may change the time of one
run, and this is not measured. Strength: `guess`.

The time limit of each job is at least twice the longest run of its
dataset. The gpu partition allows 2 days at most (`sh_part`, measured
2026-12-02).

| dataset | time limit | longest run (h) | limit divided by longest run |
|---|---|---|---|
| se | 14:00:00 | 6.18 | 2.26 |
| havid | 12:00:00 | 5.77 | 2.08 |
| vidvrd | 14:00:00 | 6.77 | 2.07 |
| kit3d | 2-00:00:00 | 18.93 | 2.54 |

The next table gives GPU-hours, the sum over independent jobs. It uses the
median of the fold s4 for kit3d and the longest run of all folds for the
maximum. The 12 runs of stage 1 and the 4 runs of each dataset in stage 2
give:

| dataset | stage 1, median | stage 1, maximum | stage 2, median | stage 2, maximum |
|---|---|---|---|---|
| se | 65.0 | 74.2 | 21.7 | 24.7 |
| havid | 38.9 | 69.3 | 13.0 | 23.1 |
| vidvrd | 44.2 | 81.2 | 14.7 | 27.1 |
| kit3d | 191.1 | 227.2 | 63.7 | 75.7 |
| total | 339.3 | 451.9 | 113.1 | 150.6 |

Both stages together need 452.4 GPU-hours at the median and 602.6 at the
maximum. Slurm runs jobs on separate GPUs when they are free. The
wall-clock time is therefore less than these sums, and it depends on the
free capacity of the partition.
