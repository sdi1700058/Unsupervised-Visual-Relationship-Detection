"""The official val and test lists of SE and VidVRD. Added 2026-10-30."""

import importlib.util
import os
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir))
_spec = importlib.util.spec_from_file_location(
    "_lists", os.path.join(ROOT, "tools", "datasets", "make_split_lists.py"))
lists = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lists)


class TestSE(unittest.TestCase):
    def test_test_is_every_clip_from_ssv2_validation(self):
        clips = ["1", "2", "3", "4", "5", "6", "7"]
        val, test = lists.se_official(clips, {"2", "5", "99"})
        self.assertEqual(test, ["2", "5"])
        self.assertTrue(set(val).isdisjoint(test))

    def test_val_is_a_seeded_share_of_the_other_clips(self):
        clips = [str(i) for i in range(100)]
        val, test = lists.se_official(clips, set(), val_share=0.15, seed=0)
        self.assertEqual(len(val), 15)
        self.assertEqual(val, lists.se_official(clips, set(), 0.15, 0)[0])
        self.assertNotEqual(val, lists.se_official(clips, set(), 0.15, 1)[0])


class TestVidVRD(unittest.TestCase):
    def test_test_is_the_official_pool_and_val_comes_from_train(self):
        train = ["t%d" % i for i in range(20)]
        val, test = lists.vidvrd_official(train, ["x1", "x2"], n_val=3)
        self.assertEqual(test, ["x1", "x2"])
        self.assertEqual(len(val), 3)
        self.assertTrue(set(val) <= set(train))

    def test_a_clip_in_train_and_in_the_test_pool_is_refused(self):
        with self.assertRaises(ValueError):
            lists.vidvrd_official(["a", "b", "c"], ["c"], n_val=1)
