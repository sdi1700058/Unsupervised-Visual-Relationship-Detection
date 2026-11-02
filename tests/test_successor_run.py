"""Tests of metrics/successor_run.py on a small synthetic export."""

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from metrics import successor as sp
from metrics import successor_run as run


class RunTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        z, f, lab, split = sp.hypercube(n_transitions=120, seed=4)
        self.labels = lab
        self.export = os.path.join(self.root, "export.npz")
        np.savez(self.export, latents=z, frame_ids=np.array(f),
                 bindings=np.zeros((len(z), 4, 2), dtype=np.int32))
        self.run_dir = os.path.join(self.root, "run")
        os.makedirs(self.run_dir)
        clips = sorted(set(x.rsplit("/", 1)[0] for x in f))
        cut = int(0.7 * len(clips))
        info = {"clips": {"train": cut, "val": 0, "test": len(clips) - cut},
                "test_clips": clips[cut:], "val_clips": []}
        with open(os.path.join(self.run_dir, "loaded_videos.json"), "w") as fh:
            json.dump({"video_ids": clips, "split_info": info}, fh)

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_rows_for_every_source_unit_and_rule(self):
        res = run.run("se", [(self.export, self.run_dir)], seeds=(0, 1),
                      labels=self.labels)
        kinds = sorted(set(r["source"] for r in res["rows"]))
        self.assertEqual(kinds, ["R1", "R2", "hypercube", "learned", "random"])
        learned = [r for r in res["rows"] if r["source"] == "learned"]
        self.assertEqual(len(learned), len(sp.UNITS) * len(sp.RULES))
        self.assertEqual(learned[0]["result"]["model"]["exact"]["micro"], 1.0)
        self.assertIn("result_test_val", learned[0])
        t = run.table(res)
        self.assertIn("| source |", t)
        self.assertIn("test+val", t)
        self.assertIn("## Summary", t)

    def test_the_dead_flag_is_computed_once_for_each_source(self):
        z, f, lab, split = sp.hypercube(n_transitions=40, seed=1)
        with mock.patch.object(run, "_dead", wraps=run._dead) as dead:
            rows = run._rows("learned", 1, z, f, lab, split, sp.UNITS,
                             sp.RULES, False)
        self.assertEqual(dead.call_count, 1)
        self.assertEqual(len(rows), len(sp.UNITS) * len(sp.RULES))
        self.assertFalse(rows[0]["dead"])
        self.assertTrue(run._dead(np.zeros((5, 3))))

    def test_vidvrd_writes_a_dash(self):
        res = run.run("vidvrd", [(self.export, self.run_dir)], seeds=(0,))
        self.assertEqual(res["rows"], [])
        self.assertIn("-", run.table(res))

    def test_second_pair_with_a_different_row_order_stops(self):
        z, f, _lab, _split = sp.hypercube(n_transitions=120, seed=4)
        export2 = os.path.join(self.root, "export2.npz")
        np.savez(export2, latents=z, frame_ids=np.array(f[::-1]),
                 bindings=np.zeros((len(z), 4, 2), dtype=np.int32))
        with self.assertRaises(ValueError):
            run.run("se", [(self.export, self.run_dir), (export2, self.run_dir)],
                   seeds=(0,), labels=self.labels)


class LineTests(unittest.TestCase):
    def test_a_row_with_no_known_transition_keeps_its_counts(self):
        r = {"source": "learned", "repeat_or_seed": 1, "unit": "frame",
             "rule": "add", "dead": False, "det": None}
        res = {"model": None, "no_change": None,
               "applicability_recall": {"micro": None, "macro": None},
               "xor": {"xor_mean": 1.5, "log2_actions_after": 3.25},
               "counts": {"test_transitions": 7, "test_known": 0,
                          "labels_without_train": 2}}
        line = run._row_line(r, res, "test")
        self.assertIn("| 7 (0) |", line)
        self.assertIn("| 1.5 | 3.2 |", line)
        self.assertEqual(line.count("|"), len(run._COLUMNS) + 1)


class SegmentTests(unittest.TestCase):
    def test_a_gap_of_more_than_one_frame_starts_a_segment(self):
        ids = ["a/000000", "a/000001", "a/000003", "a/000004", "b/000000",
               "b/000002"]
        self.assertEqual(run._segments(ids),
                         ["a#0", "a#0", "a#1", "a#1", "b#0", "b#1"])
