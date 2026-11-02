"""The state sources and the split of each row. Added 2026-10-31."""

import json
import os
import tempfile
import unittest

import numpy as np

import metrics.sources as src


def _export(path, frame_ids, n_bits=6, seed=0):
    rng = np.random.RandomState(seed)
    n = len(frame_ids)
    np.savez(path, latents=(rng.random_sample((n, n_bits)) < 0.5).astype(np.int8),
             decoded_boxes=rng.random_sample((n, 3, 4)).astype(np.float32),
             gt_boxes=rng.random_sample((n, 3, 4)).astype(np.float32),
             bindings=rng.randint(0, 3, (n, 4, 2)).astype(np.int32),
             frame_ids=np.array(frame_ids), U=4, A=2, P=2, n_bits=n_bits,
             model_name="m")


class TestFrameIds(unittest.TestCase):
    def test_clip_and_frame_come_from_the_last_slash(self):
        self.assertEqual(src.clip_of("a/b/000012"), "a/b")
        self.assertEqual(src.frame_of("a/b/000012"), 12)


class TestSplit(unittest.TestCase):
    def test_read_split_names_every_clip(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "loaded_videos.json"), "w") as f:
                json.dump({"video_ids": ["a", "b", "c", "d"],
                           "split_info": {"val_clips": ["c"], "test_clips": ["d"],
                                          "clips": {"train": 2, "val": 1, "test": 1}}}, f)
            self.assertEqual(src.read_split(d),
                             {"a": "train", "b": "train", "c": "val", "d": "test"})

    def test_a_wrong_train_count_stops(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "loaded_videos.json"), "w") as f:
                json.dump({"video_ids": ["a", "b"],
                           "split_info": {"val_clips": [], "test_clips": ["b"],
                                          "clips": {"train": 5, "val": 0, "test": 1}}}, f)
            with self.assertRaises(ValueError):
                src.read_split(d)

    def test_row_split_follows_the_clip(self):
        got = src.row_split(["a/000000", "b/000003"], {"a": "train", "b": "test"})
        self.assertEqual(list(got), ["train", "test"])


class TestTransitions(unittest.TestCase):
    def test_pairs_stay_in_one_clip_and_skip_gaps(self):
        ids = ["a/000000", "a/000001", "a/000003", "b/000004", "b/000005"]
        pre, suc = src.clip_transitions(ids)
        self.assertEqual(list(zip(pre, suc)), [(0, 1), (3, 4)])


class TestRandomSources(unittest.TestCase):
    def test_random_bits_are_one_with_chance_one_half(self):
        r = src.uniform_bits((4000, 3), seed=0)
        self.assertEqual(r.dtype, np.int8)
        np.testing.assert_allclose(r.mean(axis=0), [0.5, 0.5, 0.5], atol=0.03)
        self.assertTrue(np.array_equal(r, src.uniform_bits((4000, 3), seed=0)))
        self.assertFalse(np.array_equal(r, src.uniform_bits((4000, 3), seed=1)))

    def test_main_saves_the_random_source_as_an_export(self):
        with tempfile.TemporaryDirectory() as d:
            path, out = os.path.join(d, "e.npz"), os.path.join(d, "r.npz")
            _export(path, ["a/%06d" % i for i in range(8)])
            src.main([path, out, "--source", "random", "--seed", "2"])
            got = np.load(out)
            self.assertTrue(np.array_equal(got["latents"], src.uniform_bits((8, 6), 2)))
            self.assertEqual(int(got["P"]), 2)

    def test_load_source_random_drops_decoded_boxes(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "e.npz")
            _export(path, ["a/%06d" % i for i in range(8)])
            out = src.load_source(path, "random", seed=3)
            self.assertEqual(out["latents"].shape, (8, 6))
            self.assertNotIn("decoded_boxes", out)
            self.assertEqual(out["source"], "random")

    def test_r1_keeps_the_rate_of_each_bit(self):
        z = np.zeros((4000, 3), dtype=np.int8)
        z[:, 1] = 1
        z[:1000, 2] = 1
        r = src.random_bits(z, seed=0)
        self.assertEqual(r.dtype, np.int8)
        np.testing.assert_allclose(r.mean(axis=0), [0.0, 1.0, 0.25], atol=0.03)
        self.assertTrue(np.array_equal(r, src.random_bits(z, seed=0)))
        self.assertFalse(np.array_equal(r, src.random_bits(z, seed=1)))

    def test_r2_keeps_each_row_in_its_clip(self):
        ids = ["a/%06d" % i for i in range(6)] + ["b/%06d" % i for i in range(5)]
        perm = src.shuffle_within_clips(ids, seed=0)
        self.assertEqual(sorted(perm), list(range(11)))
        self.assertTrue(all(src.clip_of(ids[p]) == src.clip_of(ids[i])
                            for i, p in enumerate(perm)))
        self.assertFalse(np.array_equal(perm, np.arange(11)))

    def test_load_source_r2_moves_latents_and_decoded_boxes_together(self):
        ids = ["a/%06d" % i for i in range(5)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "e.npz")
            _export(path, ids)
            learned = src.load_source(path)
            r2 = src.load_source(path, "R2", seed=3)
            perm = src.shuffle_within_clips(ids, seed=3)
            self.assertTrue(np.array_equal(r2["latents"], learned["latents"][perm]))
            self.assertTrue(np.array_equal(r2["decoded_boxes"], learned["decoded_boxes"][perm]))
            self.assertTrue(np.array_equal(r2["gt_boxes"], learned["gt_boxes"]))
            self.assertEqual(list(r2["frame_ids"]), ids)

    def test_load_source_r1_has_no_decoded_boxes(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "e.npz")
            _export(path, ["a/000000", "a/000001"])
            r1 = src.load_source(path, "R1", seed=0)
            self.assertNotIn("decoded_boxes", r1)
            self.assertEqual(r1["source"], "R1")

    def test_an_unknown_source_stops(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "e.npz")
            _export(path, ["a/000000"])
            with self.assertRaises(ValueError):
                src.load_source(path, "oracle")


if __name__ == "__main__":
    unittest.main()
