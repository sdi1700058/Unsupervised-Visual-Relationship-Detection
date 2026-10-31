"""Tests of planner/operators.py."""

import unittest

import numpy as np

from planner import operators as po


class OperatorTests(unittest.TestCase):
    def setUp(self):
        self.pre = np.array([[0, 1, 0], [0, 1, 1], [1, 1, 0]], dtype=np.int8)
        self.suc = np.array([[1, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=np.int8)

    def test_weakest_keeps_each_effect_once(self):
        ops = po.weakest_operators(self.pre, self.suc)
        self.assertEqual(len(ops), 1)
        self.assertEqual(ops[0], {"pre": {0: 0}, "add": [0], "del": [], "count": 2})

    def test_ama1_keeps_each_transition_with_the_full_state(self):
        ops = po.ama1_operators(self.pre, self.suc)
        self.assertEqual(len(ops), 2)
        self.assertEqual(sorted(tuple(sorted(o["pre"].items())) for o in ops),
                         [((0, 0), (1, 1), (2, 0)), ((0, 0), (1, 1), (2, 1))])

    def test_train_transitions_only(self):
        f = ["a/000000", "a/000001", "b/000000", "b/000001"]
        z = np.array([[0], [1], [1], [0]], dtype=np.int8)
        split = np.array(["train", "train", "test", "test"])
        pre, suc = po.transitions(z, f, split)
        self.assertEqual(pre.tolist(), [[0]])
        pre, suc = po.transitions(z, f, None)
        self.assertEqual(len(pre), 2)

    def test_operators_for_each_setup(self):
        f = ["a/000000", "a/000001", "b/000000", "b/000001"]
        z = np.array([[0], [1], [1], [0]], dtype=np.int8)
        split = np.array(["train", "train", "test", "test"])
        self.assertEqual(len(po.operators_for("weakest_train", z, f, split)), 1)
        self.assertEqual(len(po.operators_for("weakest_all", z, f, split)), 2)
        self.assertEqual(len(po.operators_for("ama1_all", z, f, split)), 2)


if __name__ == "__main__":
    unittest.main()
