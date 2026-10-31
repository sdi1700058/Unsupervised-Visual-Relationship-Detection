"""Tests of metrics/naming.py."""

import unittest

import numpy as np

from metrics import naming
from metrics.triplet_eval import one_to_one

X = np.array([[2, 0], [1, 0], [0, 3], [0, 1], [1, 1], [0, 0]], dtype=float)
Y = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 0], [0, 0]], dtype=float)
CLIPS = np.array(["a", "a", "a", "b", "b", "b"])


class NamingTests(unittest.TestCase):
    def test_true_name_direction(self):
        pred, cover = naming.true_name_direction(X, Y)
        self.assertEqual(pred.tolist(), [0, 1])
        self.assertEqual(cover.tolist(), [1.0, 1.0])

    def test_name_scores_are_weighted_by_name_size(self):
        s = naming.name_scores(X, Y, np.array([0, 1]))
        self.assertEqual(s["per_name"][0], [1.0, 1.0, 1.0])
        self.assertAlmostEqual(s["per_name"][1][0], 2.0 / 3.0)
        self.assertAlmostEqual(s["precision"], (3 * 1.0 + 2 * (2.0 / 3.0)) / 5.0)

    def test_lift(self):
        got = naming.lift(X, Y, np.array([0, 1]))
        self.assertAlmostEqual(got[0], 1.0 / 0.5)
        self.assertAlmostEqual(got[1], (2.0 / 3.0) / (2.0 / 6.0))

    def test_shuffle_test_on_a_perfect_map(self):
        Xp = np.vstack([Y] * 20)
        Yp = np.vstack([Y] * 20)
        clips = np.repeat(np.arange(20), len(Y))
        out = naming.shuffle_test(Xp, Yp, clips, np.array([0, 1]), n=200)
        self.assertTrue(out[0]["passed"] and out[1]["passed"])
        self.assertEqual(out[0]["real"], 1.0)

    def test_stability_of_a_perfect_map(self):
        Xp = np.vstack([Y] * 10)
        Yp = np.vstack([Y] * 10)
        clips = np.repeat(np.arange(10), len(Y))
        out = naming.stability(Xp, Yp, clips, one_to_one)
        self.assertEqual(out, {"named_in_both": 2, "same": 1.0})

    def test_shuffle_test_rarely_passes_independent_names(self):
        # The code-review measured a pass rate of 18.5 % before the refit.
        rng = np.random.RandomState(3)
        clips = np.repeat(np.arange(50), 20)
        Xi = (rng.rand(len(clips), 20) < 0.3).astype(float)
        Yi = np.eye(5)[rng.randint(0, 5, len(clips))]
        names, _ = one_to_one(Xi, Yi)
        out = naming.shuffle_test(Xi, Yi, clips, names, n=200)
        rate = np.mean([r["passed"] for r in out.values()])
        self.assertLessEqual(rate, 0.10)
        old = naming.shuffle_test(Xi, Yi, clips, names, n=200, refit=False)
        self.assertGreater(np.mean([r["passed"] for r in old.values()]), 0.10)


if __name__ == "__main__":
    unittest.main()
