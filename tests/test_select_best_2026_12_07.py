"""Tests for runs/experiments/search_2026_12_07/select_best.py.

The choice reads `best_val_BCE` of `best_epoch.json` only. Every fixture
run also holds a `test_metrics.json` that is not valid JSON, so a reader
of that file would fail.
"""

import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sb = _load("_search1207_select_best",
           "runs/experiments/search_2026_12_07/select_best.py")

DATA = {"stage2_top": 3, "stage2_seeds": [100, 101], "kit_indexes": [0, 1, 2, 3],
        "configs": [{"index": i, "anchor": i == 0, "P": 20, "U": 40}
                    for i in range(6)]}


def write_run(root, stage, ds, index, value, seed=None):
    run = sb.run_root(root, stage, ds, index, seed)
    folder = os.path.join(run, "rep1", "video", "vidvrd", "FirstOrderSAE_x")
    os.makedirs(folder)
    with open(os.path.join(folder, "best_epoch.json"), "w") as f:
        json.dump({"best_epoch": 9, "best_val_BCE": value}, f)
    with open(os.path.join(folder, "test_metrics.json"), "w") as f:
        f.write("{not json")
    return folder


class Base(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name


class Layout(Base):

    def test_the_folders_of_the_three_stages(self):
        self.assertEqual(sb.run_root("o", "rung1", "se", 3),
                         os.path.join("o", "rung1", "se", "official", "cfg3"))
        self.assertEqual(sb.run_root("o", "rung2", "kit3d", 3, 100),
                         os.path.join("o", "rung2", "kit3d", "fold-s4",
                                      "cfg3-seed100"))

    def test_best_val_never_opens_test_metrics(self):
        write_run(self.root, "rung1", "se", 0, 0.25)
        self.assertEqual(sb.best_val(sb.run_root(self.root, "rung1", "se", 0)), 0.25)


class Top(Base):

    def test_the_best_three_and_the_anchor_go_to_rung_two(self):
        for i, v in enumerate([0.9, 0.5, 0.1, 0.3, 0.2, 0.8]):
            write_run(self.root, "rung1", "se", i, v)
        result = sb.top(self.root, DATA, "se")
        self.assertEqual(result["top"], [2, 4, 3])
        self.assertEqual(result["picks"], [2, 4, 3, 0])
        self.assertTrue(result["anchor_added"])

    def test_an_anchor_in_the_top_three_is_not_added_twice(self):
        for i, v in enumerate([0.1, 0.5, 0.2, 0.3, 0.9, 0.8]):
            write_run(self.root, "rung1", "se", i, v)
        result = sb.top(self.root, DATA, "se")
        self.assertEqual(result["picks"], [0, 2, 3])
        self.assertFalse(result["anchor_added"])

    def test_kit3d_ranks_the_kit_indexes_only(self):
        for i, v in enumerate([0.9, 0.5, 0.4, 0.3, 0.1, 0.1]):
            write_run(self.root, "rung1", "kit3d", i, v)
        self.assertEqual(sb.top(self.root, DATA, "kit3d")["top"], [3, 2, 1])

    def test_a_missing_run_stops_the_choice(self):
        for i, v in enumerate([0.9, 0.5, 0.1, 0.3, 0.2]):
            write_run(self.root, "rung1", "se", i, v)
        with self.assertRaises(sb.SelectionError):
            sb.top(self.root, DATA, "se")

    def test_allow_missing_ranks_the_runs_that_exist_and_lists_the_others(self):
        for i, v in enumerate([0.9, 0.5, 0.1, 0.3]):
            write_run(self.root, "rung1", "se", i, v)
        result = sb.top(self.root, DATA, "se", allow_missing=True)
        self.assertEqual(result["missing"], [4, 5])
        self.assertEqual(result["top"], [2, 3, 1])

    def test_a_missing_anchor_still_goes_to_rung_two(self):
        for i, v in enumerate([None, 0.5, 0.1, 0.3, 0.2, 0.8]):
            if v is not None:
                write_run(self.root, "rung1", "se", i, v)
        result = sb.top(self.root, DATA, "se", allow_missing=True)
        self.assertEqual(result["picks"], [2, 4, 3, 0])

    def test_the_command_prints_one_line_for_each_pick(self):
        for i, v in enumerate([0.9, 0.5, 0.1, 0.3, 0.2, 0.8]):
            write_run(self.root, "rung1", "se", i, v)
        path = os.path.join(self.root, "configs.json")
        with open(path, "w") as f:
            json.dump(DATA, f)
        out = io.StringIO()
        with redirect_stdout(out):
            rc = sb.main(["top", "--root", self.root, "--configs", path,
                          "--dataset", "se"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue().split(), ["se", "2", "se", "4", "se", "3",
                                                  "se", "0"])


class Winner(Base):

    def _fill(self, rung2):
        for i, v in enumerate([0.9, 0.5, 0.1, 0.3, 0.2, 0.8]):
            write_run(self.root, "rung1", "se", i, v)
        for (index, seed), v in rung2.items():
            write_run(self.root, "rung2", "se", index, v, seed)

    def test_the_lowest_mean_of_the_new_seeds_wins_and_rung_one_stays_out(self):
        # cfg2 has the best rung-1 value, but its new seeds are worse.
        self._fill({(2, 100): 0.40, (2, 101): 0.40, (4, 100): 0.30,
                    (4, 101): 0.32, (3, 100): 0.5, (3, 101): 0.5,
                    (0, 100): 0.6, (0, 101): 0.6})
        result = sb.winner(self.root, DATA, "se")
        self.assertEqual(result["winner"], 4)
        self.assertAlmostEqual(result["mean"]["4"], 0.31)
        self.assertEqual(result["rung1"]["2"], 0.1)
        self.assertEqual(len(result["winner_runs"]), 3)
        self.assertIn(os.path.join("rung1", "se", "official", "cfg4"),
                      result["winner_runs"][0])
        self.assertIn("cfg4-seed101", result["winner_runs"][2])

    def test_a_missing_seed_stops_the_choice_unless_allowed(self):
        self._fill({(2, 100): 0.40, (2, 101): 0.40, (4, 100): 0.30,
                    (3, 100): 0.5, (3, 101): 0.5, (0, 100): 0.6, (0, 101): 0.6})
        with self.assertRaises(sb.SelectionError):
            sb.winner(self.root, DATA, "se")
        result = sb.winner(self.root, DATA, "se", allow_missing=True)
        self.assertEqual(result["missing"], ["cfg4-seed101"])
        self.assertEqual(result["n_seeds"]["4"], 1)
        self.assertEqual(result["winner"], 4)

    def test_the_command_writes_the_json_file(self):
        self._fill({(i, s): 0.5 - i / 100 for i in (0, 2, 3, 4) for s in (100, 101)})
        path = os.path.join(self.root, "configs.json")
        with open(path, "w") as f:
            json.dump(DATA, f)
        target = os.path.join(self.root, "winner_se.json")
        with redirect_stdout(io.StringIO()):
            rc = sb.main(["winner", "--root", self.root, "--configs", path,
                          "--dataset", "se", "--out", target])
        self.assertEqual(rc, 0)
        with open(target) as f:
            self.assertEqual(json.load(f)["winner"], 4)


if __name__ == "__main__":
    unittest.main()
