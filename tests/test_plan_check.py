"""Tests of planner/plan_check.py with a fake decoder."""

import json
import os
import unittest

import numpy as np

from planner import plan_check as pc


def box(x):
    return [x, 10.0, x + 10.0, 20.0]


def fake_decode(states):
    """Bit 0 moves the box 10 px, bit 1 moves it 100 px."""
    z = np.asarray(states, dtype=np.float64)
    return np.array([[box(10.0 * a + 100.0 * b)] for a, b in z])


def toy_export():
    """Train clip a moves 10 px a frame. Train clip c starts far from a.
    Test clip b steps 10 px, then 100 px."""
    xs = {"a": [10, 20, 30, 40, 50], "c": [200, 210], "b": [10, 20, 120]}
    frame_ids, gt = [], []
    for clip in ("a", "c", "b"):
        for t, x in enumerate(xs[clip]):
            frame_ids.append("%s/%06d" % (clip, t))
            gt.append([box(float(x))])
    latents = np.zeros((len(frame_ids), 2), dtype=np.int8)
    latents[-2:, 0] = 1
    export = {"frame_ids": np.array(frame_ids), "gt_boxes": np.array(gt),
              "latents": latents}
    return export, {"a": "train", "c": "train", "b": "test"}


def record(trace, found, row_i=7, row_j=8, **kw):
    r = {"rule": "r", "clip": "b", "i": row_i - 7, "j": row_j - 7,
         "row_i": row_i, "row_j": row_j, "setup": "s", "planner": "blind",
         "found": found, "plan_length": kw.pop("plan_length", 1),
         "trace": trace}
    r.update(kw)
    return r


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.export, self.split = toy_export()
        self.traces = {"0": np.array([[0, 0], [1, 0]], dtype=np.int8),
                       "1": np.array([[0, 0], [0, 1]], dtype=np.int8),
                       "2": np.array([[0, 0]], dtype=np.int8)}
        plans = {"records": [record("0", True), record("1", True),
                             record("2", False, row_i=8, row_j=9)]}
        self.result = pc.check(plans, self.traces, self.export, self.split,
                               fake_decode)
        self.records = self.result["records"]

    def test_the_bound_comes_from_train_steps_inside_one_clip(self):
        self.assertEqual(self.result["motion_model"]["max_step"], 10.0)

    def test_a_plan_that_keeps_the_rules_is_valid(self):
        self.assertIs(self.records[0]["valid"], True)
        self.assertEqual(sum(self.records[0]["violations"].values()), 0)

    def test_a_jump_makes_the_plan_invalid(self):
        self.assertIs(self.records[1]["valid"], False)
        self.assertEqual(self.records[1]["violations"]["teleport"], 1)

    def test_a_plan_that_was_not_found_is_not_valid(self):
        self.assertIs(self.records[2]["valid"], False)

    def test_each_distinct_state_is_decoded_once(self):
        calls = []

        def counting_decode(states):
            calls.append(len(states))
            return fake_decode(states)
        pc.check({"records": [record("0", True), record("0", True)]},
                 self.traces, self.export, self.split, counting_decode)
        self.assertEqual(calls, [2])

    def test_the_ceiling_is_the_share_of_real_windows_that_pass(self):
        ceiling = self.result["ceiling"]["r"]
        self.assertEqual(ceiling["windows"], 2)
        self.assertEqual(ceiling["truth"], 0.5)
        self.assertEqual(ceiling["decoded"], 1.0)


class BoundTests(unittest.TestCase):
    def test_the_bound_is_the_largest_train_step(self):
        """Every true step of a train clip passes."""
        xs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18]
        frame_ids = ["a/%06d" % t for t in range(len(xs))]
        gt = np.array([[box(float(x))] for x in xs])
        model = pc.motion_bound(gt, frame_ids, ["train"] * len(xs))
        self.assertEqual(model["max_step"], 8.0)
        self.assertTrue(pc.passes(gt, model))


class TableTests(unittest.TestCase):
    def setUp(self):
        learned = [record("0", True, valid=True, plan_length=1),
                   record("1", True, valid=True, plan_length=3, i=1, j=2),
                   record("2", False, valid=False, i=2, j=3),
                   record("3", True, valid=True, i=5, j=6)]
        oracle = [record("0", True, plan_length=1),
                  record("1", True, plan_length=2, i=1, j=2),
                  record("2", True, plan_length=1, i=2, j=3)]
        self.results = {"learned_rep1": {"records": learned},
                        "oracle": {"records": oracle}}

    def test_optimal_follows_the_oracle_length(self):
        lengths = pc.oracle_lengths(self.results["oracle"]["records"])
        learned = self.results["learned_rep1"]["records"]
        self.assertEqual([pc.optimal(r, lengths) for r in learned],
                         [True, False, False, None])

    def test_the_oracle_is_neither_valid_nor_optimal(self):
        rows = dict((r["source"], r) for r in pc.summary(self.results))
        self.assertIsNone(rows["oracle"]["valid"])
        self.assertIsNone(rows["oracle"]["optimal"])
        self.assertEqual(rows["oracle"]["found"], 1.0)

    def test_the_shares_of_one_source(self):
        rows = dict((r["source"], r) for r in pc.summary(self.results))
        row = rows["learned_rep1"]
        self.assertEqual((row["tasks"], row["found"], row["valid"]),
                         (4, 0.75, 0.75))
        self.assertAlmostEqual(row["optimal"], 1.0 / 3)

    def test_start_is_goal_counts_apart_not_as_found(self):
        learned = [record("0", True, valid=True, plan_length=0,
                          reason="start_is_goal"),
                   record("1", True, valid=True, i=1, j=2, reason="found"),
                   record("2", False, valid=False, i=2, j=3,
                          reason="out_of_time")]
        oracle = [record("0", True, plan_length=1, reason="found")]
        rows = dict((r["source"], r) for r in pc.summary(
            {"learned_rep1": {"records": learned}, "oracle": {"records": oracle}}))
        row = rows["learned_rep1"]
        self.assertEqual((row["tasks"], row["start_is_goal"]), (3, 1))
        self.assertAlmostEqual(row["found"], 1.0 / 3)
        self.assertAlmostEqual(row["valid"], 1.0 / 3)
        self.assertEqual(row["optimal"], 0.0)

    def test_an_oracle_start_equal_to_goal_gives_no_optimal_length(self):
        oracle = [record("0", True, plan_length=0, reason="start_is_goal"),
                  record("1", True, plan_length=2, i=1, j=2, reason="found")]
        lengths = pc.oracle_lengths(oracle)
        self.assertEqual(len(lengths), 1)
        learned = [record("0", True, valid=True, plan_length=2, reason="found")]
        self.assertIsNone(pc.optimal(learned[0], lengths))

    def test_the_table_is_markdown(self):
        self.assertIn("| r | s | blind | learned_rep1 | 4 |",
                      pc.table(self.results))


class TestMerge(unittest.TestCase):
    def test_merge_joins_the_records_and_keeps_one_ceiling(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for k in range(2):
                paths.append(os.path.join(d, "%d.json" % k))
                with open(paths[-1], "w") as f:
                    json.dump({"records": [{"k": k}], "ceiling": {"S1": k}}, f)
            got = pc.merge(paths)
        self.assertEqual(got["records"], [{"k": 0}, {"k": 1}])
        self.assertEqual(got["ceiling"], {"S1": 0})

    def test_merge_joins_the_ceilings_of_files_with_other_rules(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for rule in ("S1", "k2"):
                paths.append(os.path.join(d, rule + ".json"))
                with open(paths[-1], "w") as f:
                    json.dump({"records": [], "ceiling": {rule: 1}}, f)
            got = pc.merge(paths)
        self.assertEqual(got["ceiling"], {"S1": 1, "k2": 1})


class SourceOfTests(unittest.TestCase):
    def test_reads_a_single_word_source(self):
        self.assertEqual(pc.source_of("plans_se_random_seed0_test.json"), "random")
        self.assertEqual(pc.source_of("plans_se_oracle_test.json"), "oracle")
        self.assertEqual(pc.source_of("plans_se_learned_test.json"), "learned")

    def test_reads_the_two_ground_truth_sources(self):
        # gt_values and gt_objects carry an underscore of their own, so a
        # plain split on "_" at a fixed position would read "gt", not the
        # whole name.
        self.assertEqual(
            pc.source_of("plans_se_gt_values_seed1_test.json"), "gt_values")
        self.assertEqual(
            pc.source_of("plans_se_gt_objects_seed0_test.json"), "gt_objects")


class CheckGuardTests(unittest.TestCase):
    def test_oracle_plans_cannot_be_checked(self):
        with self.assertRaises(SystemExit):
            pc.main(["check", "/x/plans_se_oracle_test.json", "RUN", "E.npz"])

    def test_gt_values_and_gt_objects_plans_cannot_be_checked(self):
        for name in ("plans_se_gt_values_seed0_test.json",
                     "plans_se_gt_objects_seed1_test.json"):
            with self.assertRaises(SystemExit):
                pc.main(["check", "/x/" + name, "RUN", "E.npz"])


if __name__ == "__main__":
    unittest.main()
