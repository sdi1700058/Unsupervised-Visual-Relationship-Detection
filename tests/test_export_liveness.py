"""A dead latent shows as zero bits on in every frame."""

import importlib.util
import os
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir))
_spec = importlib.util.spec_from_file_location(
    "_live", os.path.join(ROOT, "tools", "analysis", "export_liveness.py"))
live = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(live)


class TestLiveness(unittest.TestCase):
    def test_all_zero_latents_are_dead(self):
        z = np.zeros((10, 8), dtype=np.int8)
        b = np.zeros((10, 2, 2), dtype=np.int8)
        got = live.liveness(z, b)
        self.assertTrue(got["dead"])
        self.assertEqual(got["zero_frames"], 1.0)
        self.assertEqual(got["distinct_latents"], 1)

    def test_live_latents_count_bits_and_self_pairs(self):
        z = np.array([[1, 0, 1, 0], [1, 1, 1, 0]], dtype=np.int8)
        b = np.array([[[0, 0], [0, 1]], [[1, 1], [2, 2]]], dtype=np.int8)
        got = live.liveness(z, b)
        self.assertFalse(got["dead"])
        self.assertEqual(got["bits_on_mean"], 2.5)
        self.assertEqual(got["self_pair_units_mean"], 1.5)
        self.assertEqual(got["distinct_latents"], 2)
