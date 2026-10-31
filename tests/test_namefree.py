"""Tests of metrics/namefree.py and relation_match.clean."""

import unittest

import numpy as np

from metrics import namefree as nf
from metrics.relation_match import clean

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


if __name__ == "__main__":
    unittest.main()
