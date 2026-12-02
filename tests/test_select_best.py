"""Tests for the choice of the best configuration of the search of 2026-11-27.

`runs/experiments/search_2026_11_27/select_best.py` ranks the runs of a
dataset by `best_val_BCE` in `best_epoch.json`. It never reads
`test_metrics.json`, so the choice never uses a test number. Every test
builds small fixture folders in a temporary folder.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir))
SEARCH_DIR = os.path.join(ROOT, "runs", "experiments", "search_2026_11_27")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


select_best = _load("_search_select_best",
                    "runs/experiments/search_2026_11_27/select_best.py")

DATA = {"seed": 0, "stage2_top": 2, "stage2_seeds": [100, 101],
        "configs": [{"index": i} for i in range(12)]}


def _write_run(root, dataset, tag, index, value, seed=None, name="FirstOrderSAE_run"):
    """One run folder with a best_epoch.json, and a test_metrics.json that
    would break any reader of it."""
    run = select_best.run_root(root, dataset, tag, index, seed)
    folder = os.path.join(run, "rep1", "video", "vidvrd", name)
    os.makedirs(folder)
    with open(os.path.join(folder, "best_epoch.json"), "w") as f:
        json.dump({"best_epoch": 10, "best_val_BCE": value,
                   "counted_from": 0}, f)
    with open(os.path.join(folder, "test_metrics.json"), "w") as f:
        f.write("{this is not json")
    return folder


class Layout(unittest.TestCase):

    def test_the_first_stage_folder_of_a_run(self):
        self.assertEqual(
            select_best.run_root("out/s", "se", "official", 3),
            os.path.join("out/s", "se", "official", "cfg3"))

    def test_the_second_stage_folder_of_a_run(self):
        self.assertEqual(
            select_best.run_root("out/s", "kit3d", "fold-s4", 3, seed=100),
            os.path.join("out/s", "stage2", "kit3d", "fold-s4", "cfg3-seed100"))


class BestVal(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def test_it_reads_best_val_bce_of_best_epoch_json(self):
        _write_run(self.root, "se", "official", 0, 0.25)
        run = select_best.run_root(self.root, "se", "official", 0)
        self.assertEqual(select_best.best_val(run), 0.25)

    def test_it_never_reads_test_metrics_json(self):
        """The fixture holds a test_metrics.json that is not valid JSON."""
        _write_run(self.root, "se", "official", 0, 0.25)
        run = select_best.run_root(self.root, "se", "official", 0)
        self.assertEqual(select_best.best_val(run), 0.25)

    def test_a_run_without_best_epoch_json_gives_none(self):
        run = select_best.run_root(self.root, "se", "official", 0)
        os.makedirs(os.path.join(run, "rep1", "video", "vidvrd", "x"))
        self.assertIsNone(select_best.best_val(run))

    def test_two_run_folders_under_one_run_are_refused(self):
        _write_run(self.root, "se", "official", 0, 0.25, name="a")
        _write_run_second = select_best.run_root(self.root, "se", "official", 0)
        folder = os.path.join(_write_run_second, "rep1", "video", "vidvrd", "b")
        os.makedirs(folder)
        with open(os.path.join(folder, "best_epoch.json"), "w") as f:
            json.dump({"best_val_BCE": 0.2}, f)
        with self.assertRaises(ValueError):
            select_best.best_val(
                select_best.run_root(self.root, "se", "official", 0))

    def test_a_value_that_is_not_a_number_is_refused(self):
        folder = _write_run(self.root, "se", "official", 0, 0.25)
        with open(os.path.join(folder, "best_epoch.json"), "w") as f:
            f.write('{"best_val_BCE": NaN}')
        with self.assertRaises(ValueError):
            select_best.best_val(
                select_best.run_root(self.root, "se", "official", 0))


class TopIndices(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def _fill(self, dataset, tag, values):
        for index, value in enumerate(values):
            if value is not None:
                _write_run(self.root, dataset, tag, index, value)

    def test_the_two_lowest_values_come_first_lowest_first(self):
        self._fill("se", "official",
                   [0.5, 0.3, 0.4, 0.2, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
        got = select_best.top_indices(self.root, DATA, "se", "official")
        self.assertEqual(got, [3, 1])

    def test_a_tie_goes_to_the_lower_index(self):
        self._fill("se", "official", [0.5] * 12)
        got = select_best.top_indices(self.root, DATA, "se", "official")
        self.assertEqual(got, [0, 1])

    def test_only_the_runs_of_the_named_dataset_count(self):
        self._fill("se", "official", [0.5 + i / 100 for i in range(12)])
        self._fill("havid", "official", [0.1] * 12)
        got = select_best.top_indices(self.root, DATA, "se", "official")
        self.assertEqual(got, [0, 1])

    def test_a_missing_run_is_an_error_that_names_the_index(self):
        values = [0.5 + i / 100 for i in range(12)]
        values[4] = None
        self._fill("se", "official", values)
        with self.assertRaises(select_best.SelectionError) as ctx:
            select_best.top_indices(self.root, DATA, "se", "official")
        self.assertIn("4", str(ctx.exception))

    def test_allow_missing_ranks_the_runs_that_exist(self):
        values = [0.5 + i / 100 for i in range(12)]
        values[0] = None
        self._fill("se", "official", values)
        got = select_best.top_indices(self.root, DATA, "se", "official",
                                      allow_missing=True)
        self.assertEqual(got, [1, 2])


class Winner(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        self.stage1 = [0.5 + i / 100 for i in range(12)]
        self.stage1[3] = 0.20
        self.stage1[7] = 0.21
        for index, value in enumerate(self.stage1):
            _write_run(self.root, "se", "official", index, value)

    def test_the_winner_has_the_lowest_mean_over_the_three_runs(self):
        # Index 3 wins the first stage, and loses after the reruns.
        for seed, v3, v7 in ((100, 0.40, 0.22), (101, 0.41, 0.23)):
            _write_run(self.root, "se", "official", 3, v3, seed=seed)
            _write_run(self.root, "se", "official", 7, v7, seed=seed)
        got = select_best.winner(self.root, DATA, "se", "official")
        self.assertEqual(got["top"], [3, 7])
        self.assertEqual(got["winner"], 7)
        self.assertAlmostEqual(got["mean"]["7"], (0.21 + 0.22 + 0.23) / 3)
        self.assertEqual(got["values"]["3"], [0.20, 0.40, 0.41])

    def test_a_missing_rerun_is_an_error(self):
        _write_run(self.root, "se", "official", 3, 0.2, seed=100)
        with self.assertRaises(select_best.SelectionError):
            select_best.winner(self.root, DATA, "se", "official")


class CommandLine(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = os.path.join(self.tmp.name, "out")
        self.configs = os.path.join(self.tmp.name, "configs.json")
        with open(self.configs, "w") as f:
            json.dump(DATA, f)

    def _run(self, *args):
        return subprocess.run(
            [sys.executable, os.path.join(SEARCH_DIR, "select_best.py")] +
            list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            universal_newlines=True)

    def test_top_prints_one_dataset_and_index_per_line(self):
        for dataset, tag in select_best.DATASETS:
            for index in range(12):
                _write_run(self.root, dataset, tag, index,
                           0.5 + index / 100 + (0.01 if dataset == "se" else 0))
        done = self._run("top", "--root", self.root, "--configs", self.configs)
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = done.stdout.splitlines()
        self.assertEqual(lines, ["se\t0", "se\t1", "havid\t0", "havid\t1",
                                 "vidvrd\t0", "vidvrd\t1", "kit3d\t0",
                                 "kit3d\t1"])

    def test_winner_prints_json_with_one_winner_for_each_dataset(self):
        for dataset, tag in select_best.DATASETS:
            for index in range(12):
                _write_run(self.root, dataset, tag, index, 0.5 + index / 100)
            for index in (0, 1):
                for seed in (100, 101):
                    _write_run(self.root, dataset, tag, index,
                               0.45 + index / 10, seed=seed)
        done = self._run("winner", "--root", self.root, "--configs",
                         self.configs)
        self.assertEqual(done.returncode, 0, done.stderr)
        winners = json.loads(done.stdout)["winners"]
        self.assertEqual(sorted(winners), ["havid", "kit3d", "se", "vidvrd"])
        self.assertTrue(all(w["winner"] == 0 for w in winners.values()))

    def test_top_stops_with_a_status_of_one_when_a_run_is_missing(self):
        done = self._run("top", "--root", self.root, "--configs", self.configs)
        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stdout, "")


if __name__ == "__main__":
    unittest.main()
