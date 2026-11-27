"""The state sources and the split of each row."""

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


class GTValuesTests(unittest.TestCase):
    def test_gt_sources_names(self):
        self.assertEqual(src.GT_SOURCES, ("gt_values", "gt_objects"))

    def test_shape_dtype_and_mean(self):
        z = np.zeros((200, 300), dtype=np.int8)
        r = src.gt_values(z, seed=0)
        self.assertEqual(r.shape, (200, 300))
        self.assertEqual(r.dtype, np.int8)
        self.assertTrue(0.45 <= r.mean() <= 0.55)

    def test_same_seed_same_array_another_seed_another_array(self):
        z = np.zeros((50, 40), dtype=np.int8)
        a = src.gt_values(z, seed=3)
        b = src.gt_values(z, seed=3)
        c = src.gt_values(z, seed=4)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))


class GTObjectsTests(unittest.TestCase):
    def test_a_width_that_does_not_match_the_pairs_and_vocabulary_stops(self):
        # num_objs=3 gives 6 pairs. vocab_size=2 wants width 12, not 7 or 14.
        # A width below 12 can break inside a numpy broadcast by accident, so
        # this also checks a width above 12, where the extra columns of
        # `colperm` stay uninitialised and give an undefined index.
        for width in (7, 14):
            latents = np.zeros((2, width), dtype=np.int8)
            with self.assertRaises(ValueError):
                src.gt_objects(latents, ["a/000000", "a/000001"], num_objs=3,
                               vocab_size=2, seed=0)

    def test_every_fact_moves_with_the_pi_of_its_clip(self):
        # Pairs of num_objs=3, subject major, self-pairs excluded:
        # (0,1)=0 (0,2)=1 (1,0)=2 (1,2)=3 (2,0)=4 (2,1)=5. vocab_size=2, so
        # col = pair_idx * 2 + predicate. Seed 1 draws pi_a = [0, 2, 1] for
        # clip a (the first draw) and pi_b = [1, 2, 0] for clip b (the
        # second draw), both read by hand from
        # np.random.RandomState(1).permutation(3) called twice.
        frame_ids = ["a/000000", "a/000001", "b/000000"]
        latents = np.zeros((3, 12), dtype=np.int8)
        latents[0, 0] = 1    # v=0 s=0 o=1
        latents[0, 9] = 1    # v=1 s=2 o=0
        latents[1, 7] = 1    # v=1 s=1 o=2
        latents[2, 2] = 1    # v=0 s=0 o=2
        got, identity_clips = src.gt_objects(latents, frame_ids, num_objs=3,
                                             vocab_size=2, seed=1)
        expected = np.zeros((3, 12), dtype=np.int8)
        expected[0, 2] = 1   # v=0, s=pi_a(0)=0, o=pi_a(1)=2 -> pair(0,2)=1
        expected[0, 5] = 1   # v=1, s=pi_a(2)=1, o=pi_a(0)=0 -> pair(1,0)=2
        expected[1, 11] = 1  # v=1, s=pi_a(1)=2, o=pi_a(2)=1 -> pair(2,1)=5
        expected[2, 4] = 1   # v=0, s=pi_b(0)=1, o=pi_b(2)=0 -> pair(1,0)=2
        self.assertTrue(np.array_equal(got, expected))
        self.assertEqual(identity_clips, 0)
        self.assertEqual(list(got.sum(axis=1)), list(latents.sum(axis=1)))

    def test_a_single_filled_slot_gives_the_identity(self):
        frame_ids = ["a/000000", "a/000001"]
        latents = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]], dtype=np.int8)
        filled = np.zeros((2, 3), dtype=bool)
        filled[:, 0] = True
        got, identity_clips = src.gt_objects(latents, frame_ids, num_objs=3,
                                             vocab_size=1, seed=0, filled=filled)
        self.assertTrue(np.array_equal(got, latents))
        self.assertEqual(identity_clips, 1)

    def test_an_unfilled_slot_never_moves(self):
        # Seed 0 draws permutation [1, 0] for 2 filled slots, so pi swaps
        # slots 0 and 1 and fixes the unfilled slot 2.
        frame_ids = ["a/000000", "a/000001"]
        latents = np.array([[1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=np.int8)
        filled = np.array([[True, True, False], [True, True, False]])
        got, identity_clips = src.gt_objects(latents, frame_ids, num_objs=3,
                                             vocab_size=1, seed=0, filled=filled)
        expected = np.array([[0, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=np.int8)
        self.assertTrue(np.array_equal(got, expected))
        self.assertEqual(identity_clips, 0)
        # The columns of slot 2 ((0,2)=1, (1,2)=3, (2,0)=4, (2,1)=5) stay
        # zero before and after: the unfilled slot keeps no fact, and gains none.
        for col in (1, 3, 4, 5):
            self.assertEqual(list(latents[:, col]), [0, 0])
            self.assertEqual(list(got[:, col]), [0, 0])


class LoadOracleSourceTests(unittest.TestCase):
    def _oracle(self, path):
        frame_ids = ["a/000000", "a/000001"]
        latents = np.array([[1, 0], [0, 1]], dtype=np.int8)
        boxes = np.ones((2, 2, 4), dtype=np.float32)
        np.savez(path, latents=latents, gt_boxes=boxes, decoded_boxes=boxes,
                 frame_ids=np.array(frame_ids), predicates=np.array(["p0"]),
                 num_objs=2)

    def test_gt_values_writes_source_and_seed(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "oracle.npz")
            self._oracle(path)
            out = src.load_oracle_source(path, "gt_values", seed=5)
            self.assertEqual(out["source"], "gt_values")
            self.assertEqual(out["seed"], 5)
            self.assertEqual(out["latents"].shape, (2, 2))

    def test_gt_objects_writes_identity_clips(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "oracle.npz")
            self._oracle(path)
            out = src.load_oracle_source(path, "gt_objects", seed=5)
            self.assertEqual(out["source"], "gt_objects")
            self.assertEqual(out["seed"], 5)
            self.assertIn("identity_clips", out)

    def test_main_writes_an_oracle_source_export(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "oracle.npz")
            out_path = os.path.join(d, "out.npz")
            self._oracle(path)
            src.main([path, out_path, "--source", "gt_objects", "--seed", "2"])
            got = np.load(out_path)
            self.assertEqual(str(got["source"]), "gt_objects")
            self.assertEqual(int(got["seed"]), 2)
            self.assertIn("identity_clips", got.files)

    def test_an_unknown_gt_source_name_stops(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "oracle.npz")
            self._oracle(path)
            with self.assertRaises(ValueError):
                src.load_oracle_source(path, "oracle", seed=0)


if __name__ == "__main__":
    unittest.main()
