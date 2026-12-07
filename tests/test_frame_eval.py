#!/usr/bin/env python3
"""Tests for `frame_eval.py`, the frame-level parts of the addendum metrics.

Each expected number comes from hand arithmetic, or from scikit-learn when
it is installed. The toy rung and the toy clip come from
`test_triplet_eval.py`, so the addendum and triplet mAP read the same data.

    PYTHONPATH=. .venv-local/bin/python -m unittest \\
        tests.test_frame_eval
"""

import json
import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metrics import frame_eval as fe                            # noqa: E402
from tests.test_triplet_eval import _doc, _toy_rung              # noqa: E402


def _have_sklearn():
    try:
        import sklearn.metrics  # noqa: F401
        return True
    except ImportError:
        return False


class TestAveragePrecision(unittest.TestCase):

    def test_a_perfect_ranking_gives_one(self):
        self.assertEqual(fe.average_precision([1, 1, 0, 0],
                                              [0.9, 0.8, 0.2, 0.1]), 1.0)

    def test_a_reversed_ranking_gives_five_twelfths(self):
        # Positives at ranks 3 and 4: (1/3 + 2/4) / 2 = 5/12.
        self.assertAlmostEqual(fe.average_precision([1, 1, 0, 0],
                                                    [0.1, 0.2, 0.3, 0.4]),
                               5.0 / 12.0, places=12)

    def test_a_column_with_no_positive_gives_nan(self):
        self.assertTrue(math.isnan(fe.average_precision([0, 0], [0.1, 0.2])))

    def test_a_tie_of_one_positive_and_one_negative_gives_one_half(self):
        # One group: precision 1/2 at recall 1. Rank by rank it would be 1.
        self.assertEqual(fe.average_precision([1, 0], [0.5, 0.5]), 0.5)

    def test_an_all_positive_column_gives_one(self):
        self.assertEqual(fe.average_precision([1, 1, 1], [0.2, 0.9, 0.5]),
                         1.0)

    def test_a_tie_group_after_a_negative(self):
        # 0.9 is negative. The group 0.5 holds 2 positives of 3: P = 2/4.
        self.assertEqual(fe.average_precision([1, 0, 1, 0, 0],
                                              [0.5, 0.5, 0.5, 0.2, 0.9]),
                         0.5)

    @unittest.skipUnless(_have_sklearn(), "no scikit-learn")
    def test_scikit_learn_gives_the_same_numbers(self):
        from sklearn.metrics import average_precision_score
        rng = np.random.RandomState(0)
        for _ in range(200):
            y = (rng.rand(30) < 0.3).astype(int)
            if y.sum() == 0:
                continue
            s = np.round(rng.rand(30), 1)
            self.assertAlmostEqual(fe.average_precision(y, s),
                                   average_precision_score(y, s), places=12)


class TestRungAndFrames(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.spec = _toy_rung(self.tmp)

    def test_members_of_the_clip_sets(self):
        split = {"train": ["a"], "val": ["v"], "test": ["s"]}
        self.assertEqual(fe.members(split, "test"), ["s"])
        self.assertEqual(fe.members(split, "testval"), ["s", "v"])
        self.assertEqual(fe.members(split, "val"), ["v"])
        with self.assertRaises(ValueError):
            fe.members(split, "train")

    def test_frame_truth_holds_the_frames_of_the_interval(self):
        truth = fe.frame_truth(_doc("a"))
        self.assertEqual(sorted(truth), [2, 3, 4, 5])
        self.assertEqual(truth[2], [(0, 1, ("hand", "on", "cup"))])

    def test_frame_truth_drops_an_instance_with_a_missing_box(self):
        doc = _doc("a")
        doc["trajectories"][3] = doc["trajectories"][3][:1]
        self.assertEqual(fe.frame_truth(doc), {})

    def test_clip_frames_leave_out_a_frame_past_the_truth(self):
        clip = {"frames": np.arange(12)}
        got = fe.clip_frames(_doc("a"), clip)
        self.assertEqual(got, [(t, t) for t in range(10)])

    def test_load_rung_reads_every_clip(self):
        rung = fe.load_rung(self.spec)
        self.assertEqual(sorted(rung["docs"]), ["s1", "t1", "t2", "t3", "v1"])
        self.assertEqual(rung["split"]["test"], ["s1"])

    def test_load_rung_stops_when_the_export_and_the_split_differ(self):
        with open(self.spec["split"]) as f:
            doc = json.load(f)
        doc["video_ids"].append("t4")
        doc["split_info"]["clips"]["train"] = 4
        with open(self.spec["split"], "w") as f:
            json.dump(doc, f)
        with self.assertRaises(SystemExit):
            fe.load_rung(self.spec)


class TestSmallHelpers(unittest.TestCase):

    def test_mean_skip_nan(self):
        self.assertEqual(fe.mean_skip_nan([float("nan"), 1.0, 0.0]), 0.5)
        self.assertTrue(math.isnan(fe.mean_skip_nan([float("nan")])))

    def test_jsonable_turns_nan_and_inf_into_none(self):
        got = fe.jsonable({"a": float("nan"), "b": (1, np.int64(2)),
                           "c": np.float32(0.5), "d": np.array([True]),
                           "e": float("inf")})
        self.assertEqual(got, {"a": None, "b": [1, 2], "c": 0.5,
                               "d": [True], "e": None})
        json.dumps(got, allow_nan=False)
