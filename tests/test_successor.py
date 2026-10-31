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


class NumberTests(unittest.TestCase):
    def test_effect_counts_on_changed_bits(self):
        z0 = np.array([[0, 0, 1, 1]], dtype=np.int8)
        z1 = np.array([[1, 0, 0, 1]], dtype=np.int8)
        zh = np.array([[1, 1, 1, 1]], dtype=np.int8)
        tp, fp, fn = sp.effect_counts(z0, z1, zh)
        self.assertEqual((tp[0], fp[0], fn[0]), (1, 1, 1))

    def test_stern_conventions(self):
        self.assertEqual(sp.stern_pr(0, 0, 3), (1.0, 0.0))
        self.assertEqual(sp.stern_pr(0, 2, 0), (0.0, 1.0))
        self.assertEqual(sp.stern_pr(1, 1, 3), (0.5, 0.25))

    def test_applicable_needs_every_fixed_literal(self):
        eff = {"a": (np.zeros(3, bool), np.zeros(3, bool),
                     np.array([1, -1, 0], dtype=np.int8), 2)}
        z0 = np.array([[1, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=np.int8)
        self.assertEqual(sp.applicable(z0, np.array(["a", "a", "b"]), eff).tolist(),
                         [True, False, False])

    def test_ranks_count_closer_and_half_of_the_ties(self):
        cand = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int8)
        zh = np.array([[0, 0], [0, 0]], dtype=np.int8)
        z1 = np.array([[0, 0], [0, 1]], dtype=np.int8)
        self.assertEqual(sp.ranks(zh, z1, cand).tolist(), [1.0, 2.5])

    def test_xor_summary(self):
        eff = {"a": (np.array([1, 1, 0], bool), np.array([1, 0, 0], bool), None, 1),
               "b": (np.zeros(3, bool), np.zeros(3, bool), None, 1)}
        s = sp.xor_summary(eff)
        self.assertEqual((s["xor_mean"], s["xor_max"], s["n_actions"]), (0.5, 1, 2))
        self.assertAlmostEqual(s["log2_actions_after"], np.log2(3))

    def test_ranks_stops_when_a_true_successor_is_missing(self):
        cand = np.array([[0, 0], [0, 1]], dtype=np.int8)
        zh = np.array([[0, 0]], dtype=np.int8)
        z1 = np.array([[1, 1]], dtype=np.int8)
        with self.assertRaises(ValueError):
            sp.ranks(zh, z1, cand)


class EvaluateTests(unittest.TestCase):
    def test_hypercube_gives_perfect_numbers_and_no_change_does_not(self):
        z, f, lab, split = sp.hypercube(seed=1)
        r = sp.evaluate(z, f, lab, split, "segment", "union")
        self.assertEqual(r["model"]["bit_error"]["micro"], 0.0)
        self.assertEqual(r["model"]["exact"]["micro"], 1.0)
        self.assertEqual(r["model"]["hits1"]["micro"], 1.0)
        self.assertGreater(r["no_change"]["bit_error"]["micro"], 0.0)
        self.assertEqual(r["counts"]["labels_without_train"], 0)

    def test_dead_latents_tie_with_no_change(self):
        z, f, lab, split = sp.hypercube(seed=2)
        z = np.zeros_like(z)
        r = sp.evaluate(z, f, lab, split, "segment", "union")
        self.assertEqual(r["model"]["bit_error"]["micro"], r["no_change"]["bit_error"]["micro"])
        self.assertEqual(r["state_difference"]["micro"], 0.0)

    def test_counts_the_rows_without_a_label(self):
        z, f, lab, split = sp.hypercube(seed=1)
        lab = lab.copy()
        lab[0] = ""
        r = sp.evaluate(z, f, lab, split, "segment", "union")
        self.assertEqual(r["counts"]["rows_without_label"], 1)


if __name__ == "__main__":
    unittest.main()
