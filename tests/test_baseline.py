"""A reconstruction loss means nothing without the loss of a trivial model.

The author judges the rung runs by eye from `training_curve.png`. A val BCE of
0.12 says nothing alone, so each run writes `baseline.json`: the BCE and MSE a
model would score if it always predicted the mean training state. A curve
under that line learned more than the average frame. Added 2026-10-03, plan
`notes/plans/2026-10-03-train-the-rungs.md` (archived, see workbench/ARCHIVE.md) step 1.0b.

The model's `BCE` metric is Keras `binary_crossentropy` over the flattened
state, clipped to [1e-7, 1 - 1e-7], averaged over features and then over
samples (`model/losses.py`). The baseline is scored the same way.
"""

import importlib.util
import math
import os
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir))

_spec = importlib.util.spec_from_file_location(
    "_baseline", os.path.join(ROOT, "model", "train", "baseline.py"))
baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baseline)


class TestMeanBaseline(unittest.TestCase):

    def test_a_half_mean_against_zeros_and_ones_scores_log_two_and_a_quarter(self):
        train = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        val = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        got = baseline.mean_baseline(train, val)
        self.assertAlmostEqual(got["val_BCE"], math.log(2), places=5)
        self.assertAlmostEqual(got["val_MSE"], 0.25, places=6)

    def test_states_with_object_slots_are_flattened_before_scoring(self):
        train = np.full((4, 3, 2), 0.5, dtype=np.float32)
        val = np.zeros((2, 3, 2), dtype=np.float32)
        got = baseline.mean_baseline(train, val)
        self.assertAlmostEqual(got["val_BCE"], math.log(2), places=5)
        self.assertAlmostEqual(got["val_MSE"], 0.25, places=6)

    def test_a_perfect_mean_is_clipped_rather_than_infinite(self):
        train = np.ones((3, 2), dtype=np.float32)
        val = np.zeros((1, 2), dtype=np.float32)
        got = baseline.mean_baseline(train, val)
        self.assertTrue(math.isfinite(got["val_BCE"]))
        self.assertAlmostEqual(got["val_BCE"], -math.log(1e-7), places=2)

    def test_the_training_split_is_scored_too(self):
        train = np.array([[0.0], [1.0]], dtype=np.float32)
        got = baseline.mean_baseline(train, train)
        self.assertAlmostEqual(got["train_BCE"], math.log(2), places=5)
        self.assertIn("rule", got)


class TestBceFloor(unittest.TestCase):
    """The lowest BCE that a perfect copy scores on non-binary targets.

    BCE reaches 0 only where each target is 0 or 1. The MNIST panels are
    rounded to 0 and 1 (model/loaders/mnist_digits.py:8-9), so the sentinel
    reaches 1e-07. Video patches are equalised and stretched into values
    between 0 and 1 (model/loaders/image.py), so a perfect copy still scores
    the mean binary entropy of its targets. Added 2026-10-05.
    """

    def test_binary_targets_have_a_floor_of_zero(self):
        states = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        self.assertAlmostEqual(baseline.bce_floor(states), 0.0, places=5)

    def test_a_half_target_has_a_floor_of_log_two(self):
        states = np.full((3, 2, 4), 0.5, dtype=np.float32)
        self.assertAlmostEqual(baseline.bce_floor(states), math.log(2), places=5)

    def test_the_mean_baseline_reports_both_floors(self):
        train = np.full((2, 2), 0.5, dtype=np.float32)
        val = np.zeros((2, 2), dtype=np.float32)
        got = baseline.mean_baseline(train, val)
        self.assertAlmostEqual(got["train_BCE_floor"], math.log(2), places=5)
        self.assertAlmostEqual(got["val_BCE_floor"], 0.0, places=5)


class TestChunkedScoringMatchesWholeArrayFormulas(unittest.TestCase):
    """Chunking must not change the numbers it returns, only the memory it uses.

    Each test compares the chunked function against the original whole-array
    formula. The reference formula is written again here, matching the
    function before the chunked edit. The compared arrays are random states
    of shape (2503, 3, 7) with values between 0 and 1. Added 2026-10-31, fix C1.
    """

    STATES_SHAPE = (2503, 3, 7)
    SMALL_CHUNK = 100
    LARGE_CHUNK = 10000

    def setUp(self):
        self._original_chunk = baseline.CHUNK
        self.addCleanup(self._restore_chunk)
        rng = np.random.RandomState(0)
        self.states = rng.uniform(0.0, 1.0, size=self.STATES_SHAPE).astype(np.float32)
        self.reconstruction = rng.uniform(0.0, 1.0, size=self.STATES_SHAPE).astype(np.float32)

    def _restore_chunk(self):
        baseline.CHUNK = self._original_chunk

    def _assert_close(self, got, want):
        self.assertTrue(np.isclose(got, want, rtol=1e-12, atol=0.0),
                         "got {!r} want {!r}".format(got, want))

    def _reference_scores(self, mean, states):
        x = states.reshape(len(states), -1).astype(np.float64)
        p = np.clip(mean, baseline.EPSILON, 1.0 - baseline.EPSILON)
        bce = -(x * np.log(p) + (1.0 - x) * np.log(1.0 - p))
        return float(bce.mean()), float(np.square(x - mean).mean())

    def _reference_bce_floor(self, states):
        x = np.clip(states.reshape(len(states), -1).astype(np.float64),
                    baseline.EPSILON, 1.0 - baseline.EPSILON)
        return float((-(x * np.log(x) + (1.0 - x) * np.log(1.0 - x))).mean())

    def _reference_reconstruction_scores(self, states, reconstruction):
        x = states.reshape(len(states), -1).astype(np.float64)
        y = reconstruction.reshape(len(reconstruction), -1).astype(np.float64)
        p = np.clip(y, baseline.EPSILON, 1.0 - baseline.EPSILON)
        bce = -(x * np.log(p) + (1.0 - x) * np.log(1.0 - p))
        return {"BCE": float(bce.mean()), "MSE": float(np.square(x - y).mean())}

    def _check_reconstruction_scores(self, chunk):
        baseline.CHUNK = chunk
        got = baseline.reconstruction_scores(self.states, self.reconstruction)
        want = self._reference_reconstruction_scores(self.states, self.reconstruction)
        self._assert_close(got["BCE"], want["BCE"])
        self._assert_close(got["MSE"], want["MSE"])

    def _check_bce_floor(self, chunk):
        baseline.CHUNK = chunk
        got = baseline.bce_floor(self.states)
        want = self._reference_bce_floor(self.states)
        self._assert_close(got, want)

    def _check_mean_baseline(self, chunk):
        baseline.CHUNK = chunk
        train = self.states
        val = self.reconstruction
        got = baseline.mean_baseline(train, val)
        mean = train.reshape(len(train), -1).astype(np.float64).mean(axis=0)
        want_train_bce, want_train_mse = self._reference_scores(mean, train)
        want_val_bce, want_val_mse = self._reference_scores(mean, val)
        self._assert_close(got["train_BCE"], want_train_bce)
        self._assert_close(got["train_MSE"], want_train_mse)
        self._assert_close(got["val_BCE"], want_val_bce)
        self._assert_close(got["val_MSE"], want_val_mse)
        self._assert_close(got["train_BCE_floor"], self._reference_bce_floor(train))
        self._assert_close(got["val_BCE_floor"], self._reference_bce_floor(val))

    def test_reconstruction_scores_matches_the_original_formula_with_a_chunk_smaller_than_the_states(self):
        self._check_reconstruction_scores(self.SMALL_CHUNK)

    def test_reconstruction_scores_matches_the_original_formula_with_a_chunk_larger_than_the_states(self):
        self._check_reconstruction_scores(self.LARGE_CHUNK)

    def test_bce_floor_matches_the_original_formula_with_a_chunk_smaller_than_the_states(self):
        self._check_bce_floor(self.SMALL_CHUNK)

    def test_bce_floor_matches_the_original_formula_with_a_chunk_larger_than_the_states(self):
        self._check_bce_floor(self.LARGE_CHUNK)

    def test_mean_baseline_matches_the_original_formula_with_a_chunk_smaller_than_the_states(self):
        self._check_mean_baseline(self.SMALL_CHUNK)

    def test_mean_baseline_matches_the_original_formula_with_a_chunk_larger_than_the_states(self):
        self._check_mean_baseline(self.LARGE_CHUNK)


if __name__ == "__main__":
    unittest.main()
