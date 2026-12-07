"""Tests of metrics/successor_run.py on a small synthetic export."""

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from metrics import sources as src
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
        # Without --oracle there are no gt_values/gt_objects rows, so the
        # summary must not list these two sources at all.
        self.assertNotIn("gt_values", res["summary"])
        self.assertNotIn("gt_objects", res["summary"])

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
        self.assertEqual(res["summary"], {})
        self.assertIn("-", run.table(res))

    def test_second_pair_with_a_different_row_order_stops(self):
        z, f, _lab, _split = sp.hypercube(n_transitions=120, seed=4)
        export2 = os.path.join(self.root, "export2.npz")
        np.savez(export2, latents=z, frame_ids=np.array(f[::-1]),
                 bindings=np.zeros((len(z), 4, 2), dtype=np.int32))
        with self.assertRaises(ValueError):
            run.run("se", [(self.export, self.run_dir), (export2, self.run_dir)],
                   seeds=(0,), labels=self.labels)


class ValClipsTests(unittest.TestCase):
    """`clips="val"` scores the validation transitions instead of the test
    transitions. The effects stay learned on the train transitions."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        z, f, lab, _ = sp.hypercube(n_transitions=120, seed=4)
        self.z, self.f, self.labels = z, f, lab
        self.export = os.path.join(self.root, "export.npz")
        np.savez(self.export, latents=z, frame_ids=np.array(f),
                 bindings=np.zeros((len(z), 4, 2), dtype=np.int32))
        self.run_dir = os.path.join(self.root, "run")
        os.makedirs(self.run_dir)
        clips = sorted(set(x.rsplit("/", 1)[0] for x in f))
        self.train, self.val, self.test = (
            clips[:70], clips[70:95], clips[95:])
        info = {"clips": {"train": 70, "val": 25, "test": 25},
                "test_clips": self.test, "val_clips": self.val}
        with open(os.path.join(self.run_dir, "loaded_videos.json"), "w") as fh:
            json.dump({"video_ids": clips, "split_info": info}, fh)
        self.split = src.row_split(f, src.read_split(self.run_dir))

    def go(self, **kw):
        return run.run("se", [(self.export, self.run_dir)], seeds=(0,),
                       labels=self.labels, **kw)

    def learned(self, res):
        return [r for r in res["rows"] if r["source"] == "learned"]

    def test_val_scores_the_validation_transitions(self):
        res = self.go(clips="val")
        for r in self.learned(res):
            want = sp.evaluate(self.z, self.f, self.labels, self.split,
                               r["unit"], r["rule"], ("val",))
            self.assertEqual(r["result"], want)
            self.assertEqual(r["result"]["counts"]["test_transitions"], 25)

    def test_the_effects_still_come_from_the_train_transitions(self):
        val = self.go(clips="val")
        test = self.go()
        for a, b in zip(self.learned(val), self.learned(test)):
            self.assertEqual(a["result"]["counts"]["train_transitions"],
                             b["result"]["counts"]["train_transitions"])
            self.assertEqual(a["result"]["xor"], b["result"]["xor"])

    def test_the_test_values_do_not_change(self):
        for res in (self.go(), self.go(clips="test")):
            for r in self.learned(res):
                self.assertEqual(r["result"], sp.evaluate(
                    self.z, self.f, self.labels, self.split, r["unit"],
                    r["rule"], ("test",)))
                self.assertEqual(r["result_test_val"], sp.evaluate(
                    self.z, self.f, self.labels, self.split, r["unit"],
                    r["rule"], ("test", "val")))
                self.assertEqual(r["result"]["counts"]["test_transitions"], 25)
        self.assertEqual(self.go()["clips"], "test")

    def test_a_val_run_holds_no_test_clip(self):
        res = self.go(clips="val")
        self.assertEqual(res["clips"], "val")
        for r in res["rows"]:
            self.assertNotIn("result_test_val", r)

    def test_the_hypercube_control_scores_its_held_out_part_as_val(self):
        res = self.go(clips="val")
        cube = [r for r in res["rows"] if r["source"] == "hypercube"]
        self.assertTrue(cube)
        for r in cube:
            self.assertGreater(r["result"]["counts"]["test_transitions"], 0)
            self.assertEqual(r["result"]["model"]["exact"]["micro"], 1.0)

    def test_the_table_and_the_summary_name_the_clip_set(self):
        t = run.table(self.go(clips="val"))
        self.assertIn("| val |", t)
        self.assertNotIn("test+val", t)
        self.assertIn("## Summary (val,", t)
        old = run.table(self.go())
        self.assertIn("test+val", old)
        self.assertIn("## Summary (test,", old)

    def test_an_old_result_without_clips_gives_the_test_table(self):
        res = self.go()
        del res["clips"]
        self.assertIn("## Summary (test,", run.table(res))

    def test_main_writes_the_val_files_beside_the_test_files(self):
        out = os.path.join(self.root, "out")
        for clips in ("test", "val"):
            run.main(["--dataset", "se", "--pair", self.export, self.run_dir,
                      "--out", out, "--clips", clips])
        self.assertEqual(sorted(os.listdir(out)),
                         ["successor_se.json", "successor_se.md",
                          "successor_se_val.json", "successor_se_val.md"])
        with open(os.path.join(out, "successor_se_val.json")) as f:
            self.assertEqual(json.load(f)["clips"], "val")

    def test_the_default_of_main_is_the_test_clips(self):
        out = os.path.join(self.root, "out_default")
        run.main(["--dataset", "se", "--pair", self.export, self.run_dir,
                  "--out", out])
        self.assertEqual(sorted(os.listdir(out)),
                         ["successor_se.json", "successor_se.md"])

    def test_det_uses_the_rows_of_the_clip_set(self):
        seen = []

        def fake_analyse(latents, clips):
            seen.append(len(latents))
            return {"determinism": 0.5}
        with mock.patch("metrics.m6_determinism.analyse", fake_analyse):
            run._det(self.z, self.f, self.split, "val")
            run._det(self.z, self.f, self.split, "test")
        self.assertEqual(seen, [50, 50])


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


class GTSourceInvarianceTests(unittest.TestCase):
    def test_a_fixed_slot_order_for_every_clip_gives_the_same_scores(self):
        """The random-baselines design's invariance: one order for every
        clip changes no successor score, because scoring sees only bit
        positions.

        `np.random.RandomState` is a C extension type, so mock.patch cannot
        set its method directly. This test wraps the real class instead,
        and makes `permutation` always return the same non-identity order.
        """
        real_random_state = np.random.RandomState

        class _FixedPermutation(object):
            def __init__(self, seed):
                self._real = real_random_state(seed)

            def permutation(self, n):
                return np.array([1, 0, 2, 3])[:n]

            def __getattr__(self, name):
                return getattr(self._real, name)

        z, f, lab, split = sp.hypercube(n_transitions=80, seed=2)
        self.assertEqual(z.shape[1], 12)  # num_objs=4, vocab_size=1 pairs
        with mock.patch("numpy.random.RandomState", _FixedPermutation):
            z_perm, identity_clips = src.gt_objects(
                z, f, num_objs=4, vocab_size=1, seed=7)
        self.assertEqual(identity_clips, 0)
        self.assertFalse(np.array_equal(z_perm, z))
        oracle_rows = run._rows("oracle", 1, z, f, lab, split, sp.UNITS,
                                sp.RULES, False)
        gt_rows = run._rows("gt_objects", 0, z_perm, f, lab, split, sp.UNITS,
                            sp.RULES, False)
        for o, g in zip(oracle_rows, gt_rows):
            self.assertEqual(o["result"]["model"]["bit_error"]["micro"],
                             g["result"]["model"]["bit_error"]["micro"])
            self.assertEqual(o["result"]["model"]["exact"]["micro"],
                             g["result"]["model"]["exact"]["micro"])


class RunWithOracleTests(unittest.TestCase):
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
        self.oracle = os.path.join(self.root, "oracle.npz")
        boxes = np.ones((len(z), 4, 4), dtype=np.float32)
        np.savez(self.oracle, latents=z, gt_boxes=boxes, decoded_boxes=boxes,
                 frame_ids=np.array(f), predicates=np.array(["p0"]),
                 num_objs=4)

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_run_with_oracle_adds_gt_values_and_gt_objects_rows(self):
        res = run.run("se", [(self.export, self.run_dir)], oracle=self.oracle,
                      seeds=(0, 1, 2, 3, 4), labels=self.labels)
        kinds = sorted(set(r["source"] for r in res["rows"]))
        self.assertEqual(kinds, ["R1", "R2", "gt_objects", "gt_values",
                                 "hypercube", "learned", "oracle", "random"])
        for source in src.GT_SOURCES:
            seeds = sorted(set(r["repeat_or_seed"] for r in res["rows"]
                               if r["source"] == source))
            self.assertEqual(seeds, [0, 1, 2, 3, 4])
        self.assertIn("gt_values", res["summary"])
        self.assertIn("gt_objects", res["summary"])


class BeatsNoChangeTests(unittest.TestCase):
    def test_true_when_the_mean_bit_error_is_lower_than_the_floor(self):
        self.assertTrue(run.beats_no_change({"mean": 0.1}, {"mean": 0.3}))

    def test_false_when_the_mean_bit_error_is_not_lower(self):
        self.assertFalse(run.beats_no_change({"mean": 0.3}, {"mean": 0.1}))
        self.assertFalse(run.beats_no_change({"mean": 0.1}, {"mean": 0.1}))

    def test_none_when_either_side_is_missing(self):
        # Missing data is not a share, and a plain False would read as "the
        # source did not beat the floor", which is a different claim.
        self.assertIsNone(run.beats_no_change(None, {"mean": 0.1}))
        self.assertIsNone(run.beats_no_change({"mean": 0.1}, None))
        self.assertIsNone(run.beats_no_change(None, None))


def _row(source, unit, rule, bit_error, floor):
    return {"source": source, "unit": unit, "rule": rule,
            "result": {"model": {"bit_error": {"micro": bit_error},
                                 "exact": {"micro": 1.0},
                                 "hits1": {"micro": 1.0}},
                      "no_change": {"bit_error": {"micro": floor}}}}


class SummaryTests(unittest.TestCase):
    def test_beats_no_change_is_none_without_a_matching_source(self):
        rows = [_row("learned", "frame", "union", 0.1, 0.3)]
        summary = run._summary(rows, ["frame"], ["union"])
        self.assertIsNone(summary["random"]["frame"]["union"]["bit_error"])
        self.assertIsNone(summary["random"]["frame"]["union"]["beats_no_change"])

    def test_beats_no_change_tells_true_from_missing(self):
        rows = [_row("learned", "frame", "union", 0.1, 0.3)]
        summary = run._summary(rows, ["frame"], ["union"])
        self.assertTrue(summary["learned"]["frame"]["union"]["beats_no_change"])

    def test_gt_sources_are_absent_without_matching_rows(self):
        rows = [_row("learned", "frame", "union", 0.1, 0.3)]
        summary = run._summary(rows, ["frame"], ["union"])
        self.assertNotIn("gt_values", summary)
        self.assertNotIn("gt_objects", summary)

    def test_gt_sources_appear_once_their_rows_exist(self):
        rows = [_row("learned", "frame", "union", 0.1, 0.3),
                _row("gt_values", "frame", "union", 0.2, 0.3)]
        summary = run._summary(rows, ["frame"], ["union"])
        self.assertIn("gt_values", summary)
        self.assertNotIn("gt_objects", summary)
        self.assertTrue(summary["gt_values"]["frame"]["union"]["beats_no_change"])
