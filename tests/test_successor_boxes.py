"""Tests of metrics/successor_boxes.py."""

import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from metrics import successor_boxes as sb


class BoxTests(unittest.TestCase):
    def test_box_error_skips_slots_without_a_true_box(self):
        true = np.array([[[10, 10, 20, 20], [0, 0, 0, 0]]], dtype=np.float32)
        pred = np.array([[[12, 10, 20, 24], [50, 50, 60, 60]]], dtype=np.float32)
        self.assertAlmostEqual(sb.box_error(pred, true), 1.5)

    def test_errors_splits_the_stack_in_three(self):
        root = tempfile.mkdtemp()
        try:
            true = np.array([[[0, 0, 0, 0]], [[10, 10, 20, 20]]], dtype=np.float32)
            export = os.path.join(root, "e.npz")
            np.savez(export, gt_boxes=true)
            pred = os.path.join(root, "p.npz")
            np.savez(pred, pre=np.array([0]), suc=np.array([1]))
            decoded = os.path.join(root, "d.npy")
            np.save(decoded, np.array([[[10, 10, 20, 22]], [[0, 0, 0, 0]],
                                       [[10, 10, 20, 20]]], dtype=np.float32))
            e = sb.errors(pred, decoded, export)
            self.assertAlmostEqual(e["model"], 0.5)
            self.assertAlmostEqual(e["decoder"], 0.0)
            self.assertAlmostEqual(e["no_change"], 15.0)
        finally:
            shutil.rmtree(root)

    def test_write_command_defaults_to_segment_and_union(self):
        with mock.patch.object(sb, "write_predictions", return_value="p") as wp:
            sb.main(["write", "--dataset", "se", "--export", "E.npz",
                    "--run", "R", "--out", "O"])
            wp.assert_called_once_with("se", "E.npz", "R", "O",
                                       unit="segment", rule="union")

    def test_write_command_forwards_unit_and_rule(self):
        with mock.patch.object(sb, "write_predictions", return_value="p") as wp:
            sb.main(["write", "--dataset", "se", "--export", "E.npz",
                    "--run", "R", "--out", "O",
                    "--unit", "neighbour", "--rule", "safe"])
            wp.assert_called_once_with("se", "E.npz", "R", "O",
                                       unit="neighbour", rule="safe")
