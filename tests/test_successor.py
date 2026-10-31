"""Tests of metrics/successor.py, part 1: transitions, effects, prediction."""

import unittest

import numpy as np

from metrics import successor as sp


def ids(clip, n):
    return ["%s/%06d" % (clip, t) for t in range(n)]


class TransitionTests(unittest.TestCase):
    def test_segment_goes_from_first_to_last_row_of_each_run(self):
        f = ids("a", 5) + ids("b", 2)
        lab = np.array(["x", "x", "y", "y", "y", "x", ""])
        pre, suc, act = sp.segment_transitions(f, lab)
        self.assertEqual(list(zip(pre, suc, act)), [(0, 1, "x"), (2, 4, "y")])

    def test_a_run_of_one_row_gives_no_segment(self):
        pre, _suc, _act = sp.segment_transitions(ids("a", 3), np.array(["x", "y", "z"]))
        self.assertEqual(len(pre), 0)

    def test_neighbour_needs_one_frame_apart_and_one_label(self):
        f = ["a/000000", "a/000001", "a/000003", "a/000004"]
        lab = np.array(["x", "x", "x", "y"])
        pre, suc, act = sp.neighbour_transitions(f, lab)
        self.assertEqual(list(zip(pre, suc, act)), [(0, 1, "x")])


class EffectTests(unittest.TestCase):
    def setUp(self):
        self.z0 = np.array([[0, 1, 0], [0, 1, 1]], dtype=np.int8)
        self.z1 = np.array([[1, 0, 0], [1, 1, 0]], dtype=np.int8)
        self.act = np.array(["a", "a"])

    def test_union_rule(self):
        add, dele, pre, count = sp.learn_effects(self.z0, self.z1, self.act)["a"]
        self.assertEqual(list(add), [True, False, False])
        self.assertEqual(list(dele), [False, True, True])
        self.assertEqual(list(pre), [0, 1, -1])
        self.assertEqual(count, 2)

    def test_safe_rule_drops_effects_that_a_post_state_contradicts(self):
        add, dele, _pre, _count = sp.learn_effects(self.z0, self.z1, self.act, rule="safe")["a"]
        self.assertEqual(list(add), [True, False, False])
        self.assertEqual(list(dele), [False, False, True])

    def test_prediction_and_unknown_action(self):
        eff = sp.learn_effects(self.z0, self.z1, self.act)
        z_hat, known = sp.predict(np.array([[0, 1, 1], [1, 1, 1]], dtype=np.int8),
                                  np.array(["a", "b"]), eff)
        self.assertEqual(z_hat[0].tolist(), [1, 0, 0])
        self.assertEqual(z_hat[1].tolist(), [1, 1, 1])
        self.assertEqual(known.tolist(), [True, False])


class HypercubeTests(unittest.TestCase):
    def test_constant_effects_are_predicted_exactly(self):
        z, f, lab, split = sp.hypercube(seed=3)
        for unit in sp.UNITS:
            pre, suc, act = sp.TRANSITIONS[unit](f, lab)
            train = split[pre] == "train"
            test = split[pre] == "test"
            for rule in sp.RULES:
                eff = sp.learn_effects(z[pre[train]], z[suc[train]], act[train], rule)
                z_hat, known = sp.predict(z[pre[test]], act[test], eff)
                self.assertTrue(known.all())
                self.assertTrue((z_hat == z[suc[test]]).all(), (unit, rule))


if __name__ == "__main__":
    unittest.main()
