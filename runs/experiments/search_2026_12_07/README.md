# The hyperparameter search of 2026-12-07

This folder holds the scripts of the cheaper FOSAE hyperparameter search.
The design is `workbench/notes/plans/2026-12-07-search/design.md`. It
replaces the plan of `runs/experiments/search_2026_11_27/`, which never ran.
That folder stays as a record. This folder submits nothing by itself.

## The rule on the clip sets

- Training uses the train clips only.
- Every choice uses the validation loss only: `best_val_BCE` of
  `best_epoch.json`. `select_best.py` never opens `test_metrics.json`.
  `tests/test_select_best_2026_12_07.py` checks this with a
  `test_metrics.json` that is not valid JSON.
- The planning of the search runs uses the validation clips only
  (`CLIPS=val`). The plans found go beside the choice. They do not make it.
- The test clips score the 3 runs of each winner once, for the row
  "FOSAE tuned" (`final_eval.sh`).
- KIT uses the fold s4 for test and the fold s3 for validation.

## Files

- `make_configs.py` makes `configs.json`: 24 configurations. The indexes 0
  to 11 are the 12 of the search of 2026-11-27, in the same order. Index 0
  is the anchor (the zs0 arm). The indexes 12 to 23 come from a second
  balanced draw with the seed 1, with no point of the first 12.
- `select_best.py` makes the choices. `top` gives the best 3 of rung 1 and
  the anchor. `winner` gives the pick with the lowest mean of its 2 rung-2
  seeds. The rung-1 value is shown, and it is not in the mean.
- `submit.sh` submits one stage: `STAGE=1`, `STAGE=2` or `STAGE=long`.
- `chain.sh` is the CPU job after each stage of a dataset.
- `final_eval.sh` submits the test evaluation of the winners.

## The configurations

The grid has 72 points: P 10, 20, 40, U 20, 40, 80, zero-suppression 0 or
0.1, temperature 1 to 0.7 or 5 to 0.5, learning rate 0.001 or 0.0003.

- In the 24 configurations, each value of P and U occurs 8 times. Each
  value of a knob with two values occurs 12 times. Each pair of these three
  knobs fills its four cells with 6 configurations.
- The first 12 and the last 12 are balanced in the same way, each alone.
- SE, HA-ViD and VidVRD run the 24 configurations. KIT runs the indexes 0
  to 11 only (`kit_indexes`).
- A run has 1000 epochs. The schedules are fractions of the epochs. The
  zero-suppression arms count their best epoch from epoch 333, and the
  other arms from epoch 0. The run of 3000 epochs counts from epoch 1000.

## The stages

1. Rung 1: each configuration of each dataset, 1000 epochs, `SEED` = the
   index. KIT goes first. 84 runs: KIT 12, and 24 for each of the other
   datasets.
2. For each dataset, a CPU job `next` starts after all rung-1 runs of that
   dataset (`afterany` on the real ids of the training jobs). It runs
   `select_best.py top`, submits rung 2 of the dataset, makes the exports of
   the rung-1 runs, and submits the validation planning of each rung-1 run.
   The planning uses blind A*, 60 s, 4 GB and the shared validation task
   file of `workbench/eval/pipeline/2026-11-01/<ds>/`.
3. Rung 2: the best 3 and the anchor, `SEED` 100 and 101, 1000 epochs.
4. For each dataset, a CPU job `after2` starts after rung 2 of that
   dataset. It runs `select_best.py winner`, writes `winner_<ds>.json`,
   submits the 3000-epoch run of the winner (`SEED` 200, not KIT), and makes
   the exports of the rung-2 runs.
5. The session runs `final_eval.sh`.

Both chain commands use `--allow-missing`. A failed run is listed under
`missing` in `top_<ds>.json` or `winner_<ds>.json`.

## Where the results go

- Runs: `out/search-2026-12-07/<stage>/<ds>/<tag>/cfg<i>[-seed<s>]`, with
  the stages `rung1`, `rung2` and `long`.
- Validation plans: `out/search-2026-12-07/val-plans/<ds>/cfg<i>/<name>/`.
  The name of KIT is `kit`.
- Job ids, the choices and the log: `workbench/eval/training/2026-12-07-search/`
  (`ids_<stage>_<ds>.txt`, `top_<ds>.json`, `winner_<ds>.json`, `submit.log`).
- Test evaluation: `workbench/eval/pipeline/2026-12-07-tuned/<name>/`.

## Commands

Run each command from the public root. A dry run prints the calls of the
launcher and the `sbatch` lines, and it runs neither:

    DRY_RUN=1 STAGE=1 bash runs/experiments/search_2026_12_07/submit.sh

Ask the author before a real run. Then submit rung 1 once:

    STAGE=1 bash runs/experiments/search_2026_12_07/submit.sh

The chain submits the other stages. When every job `after2` is done, make
a dry run of the test evaluation, and then submit it:

    DRY_RUN=1 bash runs/experiments/search_2026_12_07/final_eval.sh
    bash runs/experiments/search_2026_12_07/final_eval.sh

## Settings of the jobs

- Time limits at 1000 epochs: SE 5 h, HA-ViD 4 h, VidVRD 5 h, KIT 13 h.
  At 3000 epochs: SE 14 h, HA-ViD 12 h, VidVRD 14 h. Each limit is twice
  the longest run of its dataset (design.md, section 4).
- A configuration with U 80 runs on a P100 or V100 GPU, with 16 GB or more.
  GPU memory is measured for U 40 only. The other runs use the default GPU
  constraint of `train_rung.sh`.
- All training runs use GPUs. A CPU test (job 55069576) took 1904 s for 10
  epochs with 1 thread. A GPU takes about 4 to 7 s for each epoch.
- The CPU jobs of the chain ask for 2 CPUs, 32 GB and 6 h. One export used
  19 to 22 GB (MaxRSS of 5 jobs `export-runs`, sacct).
- The gpu QOS accepts 100 submitted jobs for each user. Rung 1 submits 84.

## The cost

The design gives about 253 GPU hours for 119 runs, against 452 to 603 for
the plan of 2026-11-27 (design.md, section 4, derived). The wall clock is a
guess: 18 to 50 hours before the test evaluation, because of the queue.
