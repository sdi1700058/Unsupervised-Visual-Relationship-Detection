"""Tests of metrics/namefree.py and relation_match.clean."""

import unittest

import numpy as np

from metrics import namefree as nf
from metrics.relation_match import clean
from tests.test_triplet_eval import _doc, _rows

L = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=bool)


class NameFreeTests(unittest.TestCase):
    def test_perfect_clusters_score_one(self):
        self.assertEqual(nf.bcubed_extended(L, L)["f1"], 1.0)
        got = nf.cpr_pcpr(L, L)
        self.assertEqual((got["cpr"], got["pcpr"]), (1.0, 1.0))
        got = nf.vmeasure_ari(L, L)
        self.assertEqual((got["v_measure"], got["ari"]), (1.0, 1.0))

    def test_one_big_cluster(self):
        C = np.ones((4, 1), dtype=bool)
        b = nf.bcubed_extended(C, L)
        self.assertAlmostEqual(b["precision"], 0.5)
        self.assertAlmostEqual(b["recall"], 1.0)
        got = nf.cpr_pcpr(C, L)
        self.assertAlmostEqual(got["cpr"], 4.0 / 12.0)
        self.assertAlmostEqual(got["pcpr"], 4.0 / 12.0 * 1.0 / 2.0)

    def test_rows_with_no_true_name_are_left_out(self):
        C = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1]], dtype=bool)
        Lx = np.vstack([L, np.zeros((1, 2), dtype=bool)])
        self.assertEqual(nf.bcubed_extended(C, Lx)["rows"], 4)

    def test_clean_drops_repeats_and_self_pairs(self):
        self.assertEqual(clean([(1, 2), (2, 1), (1, 1), (1, 2)]), [(1, 2)])
        self.assertEqual(clean([(1, 2), (2, 1)], ordered=True), [(1, 2), (2, 1)])

    def test_vmeasure_clusters_a_row_by_its_largest_count(self):
        # Each row has two predicates on, so no row passes the strict count.
        X = np.array([[2, 1], [3, 1], [1, 2], [0, 5], [0, 0]], dtype=float)
        Lx = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 0]], dtype=bool)
        got = nf.vmeasure_ari(X, Lx)
        self.assertEqual((got["v_measure"], got["ari"]), (1.0, 1.0))
        self.assertEqual(got["rows"], 4)
        self.assertEqual(got["strict_rows"], 1)

    def test_vmeasure_breaks_a_tie_to_the_lowest_predicate(self):
        X = np.array([[1, 1], [1, 1], [0, 1], [0, 1]], dtype=float)
        got = nf.vmeasure_ari(X, L)
        self.assertEqual((got["v_measure"], got["ari"]), (1.0, 1.0))


def _toy_export(on_bits):
    """The toy clip of `test_triplet_eval.py`, with the bits `on_bits` on.

    Unit 0 binds slots (0, 1), unit 1 binds slots (1, 0), P = 2. The truth
    holds (hand, on, cup) on the frames [2, 6).
    """
    latents, bindings, _ = _rows()
    latents[:] = 0
    latents[:, on_bits] = 1
    clip = {"frames": np.arange(len(latents)), "latents": latents,
            "bindings": bindings}
    return {"P": 2, "N": 3, "clips": {"a": clip}}


class FrameMatchingTests(unittest.TestCase):
    def test_every_predicate_on_every_pair_scores_as_the_flood(self):
        got = nf.frame_matching({"a": _doc("a")}, _toy_export([0, 1, 2, 3]),
                                ["a"])
        self.assertEqual(got["frames"], 4)
        self.assertEqual(got["coverage_weighted_score"],
                         got["flood_coverage_weighted_score"])
        self.assertEqual(got["mean_matched_similarity"],
                         got["flood_mean_matched_similarity"])
        # Four triples (2 predicates, 2 ordered pairs) against one truth.
        self.assertAlmostEqual(got["coverage_weighted_score"], 0.25)

    def test_two_predicates_on_one_pair_are_two_relations(self):
        got = nf.frame_matching({"a": _doc("a")}, _toy_export([0, 1]), ["a"])
        self.assertAlmostEqual(got["coverage_weighted_score"], 0.5)
        self.assertAlmostEqual(got["mean_matched_similarity"], 1.0)

    def test_a_true_relation_of_a_track_with_itself_is_left_out(self):
        doc = _doc("a", relations=((0, 0, "on", 2, 6),))
        got = nf.frame_matching({"a": doc}, _toy_export([0]), ["a"])
        self.assertEqual(got["frames"], 0)


if __name__ == "__main__":
    unittest.main()
