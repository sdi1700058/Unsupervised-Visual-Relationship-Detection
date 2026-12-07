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

    def test_a_found_plan_gets_a_steps_result(self):
        """The fixture windows span two rows, row i to row i + 1, so they
        hold no intermediate frame. `steps` is still written, with None
        values and a count of 0."""
        no_steps = {"mse": None, "iou": None, "baseline_mse": None,
                    "ratio": None, "count": 0, "object_frames": 0,
                    "per_frame_mse": [], "per_frame_iou": [],
                    "resample_free": None}
        self.assertEqual(self.records[0]["steps"], no_steps)
        self.assertEqual(self.records[1]["steps"], no_steps)

    def test_a_plan_not_found_gets_no_steps_result(self):
        self.assertIsNone(self.records[2]["steps"])

    def test_summary_aggregates_steps(self):
        rows = pc.summary({"s": self.result})
        row = rows[0]
        self.assertEqual(row["steps"],
                         {"median_mse": None, "mean_mse": None,
                          "median_ratio": None, "mean_iou": None,
                          "n_plans": 0, "n_ratio": 0})


class StepsIntegrationTests(unittest.TestCase):
    """`check()` on a window wide enough to hold one intermediate frame."""

    def setUp(self):
        self.export, self.split = toy_export()
        # Clip "b" has rows 7, 8, 9 (xs 10, 20, 120). A window from row 7 to
        # row 9 has row 8 as its one intermediate frame.
        self.traces = {"0": np.array([[0, 0], [1, 0], [1, 0]], dtype=np.int8)}
        plans = {"records": [record("0", True, row_i=7, row_j=9,
                                    plan_length=2)]}
        self.result = pc.check(plans, self.traces, self.export, self.split,
                               fake_decode)
        self.steps = self.result["records"][0]["steps"]

    def test_the_box_error_matches_the_hand_computation(self):
        # Plan interior decodes to box(10). The real middle row of clip "b"
        # (t=1) is box(20). Squared error on both x sides: 100 + 100 = 200.
        self.assertAlmostEqual(self.steps["mse"], 200.0)
        self.assertEqual(self.steps["count"], 1)
        self.assertEqual(self.steps["object_frames"], 1)
        self.assertIs(self.steps["resample_free"], True)
        self.assertEqual(self.steps["per_frame_mse"], [200.0])

    def test_the_baseline_is_the_linear_interpolation_of_the_real_endpoints(self):
        # Real endpoints box(10) and box(120) interpolate to box(65) at the
        # one intermediate step. Error against the real box(20) middle row:
        # dx=45 on both sides -> 2025 + 2025 = 4050.
        self.assertAlmostEqual(self.steps["baseline_mse"], 4050.0)
        self.assertAlmostEqual(self.steps["ratio"], 200.0 / 4050.0)

    def test_summary_of_the_one_plan_matches_its_own_steps_result(self):
        rows = pc.summary({"s": self.result})
        row = rows[0]["steps"]
        self.assertEqual(row["median_mse"], self.steps["mse"])
        self.assertEqual(row["mean_mse"], self.steps["mse"])
        self.assertEqual(row["median_ratio"], self.steps["ratio"])
        self.assertEqual(row["mean_iou"], self.steps["iou"])
        self.assertEqual((row["n_plans"], row["n_ratio"]), (1, 1))


class StepErrorsTests(unittest.TestCase):
    """Tests of `plan_check.step_errors` against a toy plan and window."""

    def test_equal_boxes_give_zero_mse_and_full_iou(self):
        real = np.array([[box(0.0)], [box(10.0)], [box(20.0)], [box(30.0)]])
        got = pc.step_errors(real, real)
        self.assertEqual(got["mse"], 0.0)
        self.assertEqual(got["iou"], 1.0)
        self.assertEqual(got["count"], 2)

    def test_a_2px_shift_in_x_gives_the_hand_computed_mse(self):
        """One intermediate frame, no resampling needed. The shift of 2 px
        in x moves both x sides of the box. The squared error of the one
        scored object-frame is 2**2 + 2**2 = 8."""
        real = np.array([[box(0.0)], [box(10.0)], [box(20.0)]])
        plan = np.array([[box(0.0)], [box(12.0)], [box(20.0)]])
        got = pc.step_errors(plan, real)
        self.assertEqual(got["mse"], 8.0)
        self.assertEqual(got["count"], 1)

    def test_one_interior_state_resamples_to_three_real_frames(self):
        """A plan with one interior state against a window with three
        intermediate frames repeats that one state three times, as
        `extract_intermediate_states` resamples by nearest index. The box
        error is then the mean of the three hand-computed squared errors."""
        real = np.array([[box(0.0)], [box(0.0)], [box(10.0)], [box(20.0)],
                         [box(100.0)]])
        plan = np.array([[box(0.0)], [box(5.0)], [box(100.0)]])
        got = pc.step_errors(plan, real)
        # box(5) vs box(0): dx=5 on both sides -> 25+25=50
        # box(5) vs box(10): dx=-5 on both sides -> 25+25=50
        # box(5) vs box(20): dx=-15 on both sides -> 225+225=450
        self.assertAlmostEqual(got["mse"], (50.0 + 50.0 + 450.0) / 3.0)
        self.assertEqual(got["count"], 3)

    def test_swapped_slots_give_the_same_error_as_unswapped(self):
        """The slots are matched once by the Hungarian assignment of
        `plan_score.match_slots`. The order the decoder hands back the
        slots in does not change the score."""
        real = np.array([[box(0.0), box(100.0)],
                         [box(10.0), box(110.0)],
                         [box(20.0), box(120.0)]])
        unswapped = np.array([[box(0.0), box(100.0)],
                              [box(12.0), box(112.0)],
                              [box(20.0), box(120.0)]])
        swapped = np.array([[box(100.0), box(0.0)],
                            [box(112.0), box(12.0)],
                            [box(120.0), box(20.0)]])
        a = pc.step_errors(unswapped, real)
        b = pc.step_errors(swapped, real)
        self.assertEqual(a["mse"], b["mse"])
        self.assertEqual(a["iou"], b["iou"])
        self.assertEqual(a["mse"], 8.0)

    def test_a_plan_of_length_one_resamples_its_start_state_to_show_the_jump(self):
        """A plan of length 1 has no interior state of its own. Against a
        window with an intermediate frame, `extract_intermediate_states`
        repeats the start state there instead of giving up. The error this
        gives shows that the plan missed the real motion, rather than
        hiding the fact."""
        real = np.array([[box(0.0)], [box(10.0)], [box(100.0)]])
        plan = np.array([[box(0.0)], [box(100.0)]])  # start and goal only
        got = pc.step_errors(plan, real)
        # Resampled prediction is box(0) (the start, repeated). Real middle
        # is box(10): dx=10 on both sides -> 100 + 100 = 200.
        self.assertEqual(got["mse"], 200.0)
        self.assertEqual(got["iou"], 0.0)
        # Baseline: box(0) and box(100) interpolate to box(50) at the one
        # step. Against the real box(10): dx=40 on both sides -> 3200.
        self.assertAlmostEqual(got["baseline_mse"], 3200.0)
        self.assertAlmostEqual(got["ratio"], 200.0 / 3200.0)
        self.assertEqual(got["count"], 1)
        self.assertEqual(got["object_frames"], 1)
        self.assertIs(got["resample_free"], False)

    def test_a_window_with_no_intermediate_frame_gives_none(self):
        real = np.array([[box(0.0)], [box(10.0)]])  # start and goal only
        plan = np.array([[box(0.0)], [box(5.0)], [box(10.0)]])
        got = pc.step_errors(plan, real)
        self.assertEqual(got, {"mse": None, "iou": None, "baseline_mse": None,
                               "ratio": None, "count": 0, "object_frames": 0,
                               "per_frame_mse": [], "per_frame_iou": [],
                               "resample_free": None})

    def test_an_object_missing_at_the_start_is_excluded_even_if_present_mid(self):
        """`plan_score.score_window` takes the real start and goal boxes as
        `endpoints`, and drops an object missing at either one from every
        frame of the window. A wrong guess for that object then does not
        enter the mean, even where its true box is present."""
        zero = [0.0, 0.0, 0.0, 0.0]
        real = np.array([[box(0.0), zero],
                         [box(10.0), box(500.0)],
                         [box(20.0), box(520.0)]])
        plan = np.array([[box(0.0), zero],
                         [box(10.0), box(999.0)],
                         [box(20.0), box(520.0)]])
        got = pc.step_errors(plan, real)
        self.assertEqual(got["mse"], 0.0)
        self.assertEqual(got["iou"], 1.0)
        self.assertEqual(got["object_frames"], 1)
        self.assertIs(got["resample_free"], True)

    def test_two_interior_states_resample_to_three_frames_by_round_half_even(self):
        """`extract_intermediate_states` picks the nearest index with
        `np.round`, which rounds 0.5 down to 0. Two interior states against
        three intermediate frames therefore give the order [0, 0, 1], not
        an even spread."""
        real = np.array([[box(0.0)], [box(0.0)], [box(10.0)], [box(60.0)],
                         [box(100.0)]])
        plan = np.array([[box(-1.0)], [box(5.0)], [box(50.0)], [box(101.0)]])
        got = pc.step_errors(plan, real)
        # Resampled order is [box(5), box(5), box(50)].
        # box(5) vs box(0): dx=5 -> 25+25=50
        # box(5) vs box(10): dx=-5 -> 25+25=50
        # box(50) vs box(60): dx=-10 -> 100+100=200
        self.assertAlmostEqual(got["mse"], (50.0 + 50.0 + 200.0) / 3.0)
        self.assertEqual(got["count"], 3)
        self.assertIs(got["resample_free"], False)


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


class ValClipSetTests(unittest.TestCase):
    """The plan files of the clip set val go through check and summary."""

    def setUp(self):
        self.export, _ = toy_export()
        # Clip b is a validation clip. The bound still comes from train.
        self.split = {"a": "train", "c": "train", "b": "val"}
        self.traces = {"0": np.array([[0, 0], [1, 0]], dtype=np.int8),
                       "1": np.array([[0, 0], [0, 1]], dtype=np.int8)}
        self.plans = {"task_splits": ["val"],
                      "records": [record("0", True), record("1", True)]}

    def test_the_bound_comes_from_the_train_clips_only(self):
        res = pc.check(self.plans, self.traces, self.export, self.split,
                       fake_decode)
        self.assertEqual(res["motion_model"]["max_step"], 10.0)

    def test_check_gives_the_same_verdicts_as_for_the_test_clip_set(self):
        test_split = {"a": "train", "c": "train", "b": "test"}
        want = pc.check({"task_splits": ["test"],
                         "records": [record("0", True), record("1", True)]},
                        self.traces, self.export, test_split, fake_decode)
        got = pc.check(self.plans, self.traces, self.export, self.split,
                       fake_decode)
        self.assertEqual([r["valid"] for r in got["records"]],
                         [r["valid"] for r in want["records"]])
        self.assertEqual(got["ceiling"], want["ceiling"])

    def test_check_keeps_the_clip_set_of_the_plans(self):
        res = pc.check(self.plans, self.traces, self.export, self.split,
                       fake_decode)
        self.assertEqual(res["task_splits"], ["val"])

    def test_summary_and_table_of_val_plans(self):
        res = pc.check(self.plans, self.traces, self.export, self.split,
                       fake_decode)
        rows = pc.summary({"learned": res})
        self.assertEqual((rows[0]["tasks"], rows[0]["found"],
                          rows[0]["valid"]), (2, 1.0, 0.5))
        self.assertIn("| r | s | blind | learned | 2 |", pc.table({"learned": res}))

    def test_source_of_reads_the_file_names_of_the_clip_set_val(self):
        for name, want in (
                ("plans_se_learned_val.json", "learned"),
                ("plans_se_random_seed2_val.json", "random"),
                ("plans_se_oracle_val.json", "oracle"),
                ("plans_se_gt_values_seed1_val.json", "gt_values"),
                ("plans_se_gt_objects_seed0_val.json", "gt_objects"),
                ("plans_se_learned_val_checked.json", "learned")):
            self.assertEqual(pc.source_of("/x/" + name), want)

    def write_plans(self, folder, name, task_splits):
        path = os.path.join(folder, name + ".json")
        doc = {"records": [{"rule": "r"}], "ceiling": {"r": 1}}
        if task_splits is not None:
            doc["task_splits"] = task_splits
        with open(path, "w") as f:
            json.dump(doc, f)
        return path

    def test_merge_joins_files_of_one_clip_set_val(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            paths = [self.write_plans(d, "a", ["val"]),
                     self.write_plans(d, "b", ["val"])]
            got = pc.merge(paths)
        self.assertEqual(len(got["records"]), 2)
        self.assertEqual(got["task_splits"], ["val"])

    def test_merge_stops_when_val_meets_another_clip_set(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            val = self.write_plans(d, "v", ["val"])
            for name, splits in (("t", ["test"]), ("tv", ["test", "val"]),
                                 ("old", None)):
                other = self.write_plans(d, name, splits)
                with self.assertRaises(SystemExit) as stop:
                    pc.merge([val, other])
                self.assertIn("clip set", str(stop.exception.code))
                with self.assertRaises(SystemExit):
                    pc.merge([other, val])

    def test_merge_of_the_old_clip_sets_does_not_change(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            paths = [self.write_plans(d, "t", ["test"]),
                     self.write_plans(d, "tv", ["test", "val"]),
                     self.write_plans(d, "old", None)]
            got = pc.merge(paths)
        self.assertEqual(len(got["records"]), 3)

    def test_the_table_command_stops_on_sources_of_other_clip_sets(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            val = self.write_plans(d, "v", ["val"])
            test = self.write_plans(d, "t", ["test"])
            with self.assertRaises(SystemExit) as stop:
                pc.main(["table", os.path.join(d, "out"),
                         "learned=" + val, "oracle=" + test])
            self.assertIn("clip set", str(stop.exception.code))


class CheckCommandTests(unittest.TestCase):
    """`check` on the files of the clip set val, with a fake decoder."""

    def test_check_writes_the_checked_files_of_a_val_plans_file(self):
        import sys
        import tempfile
        import types
        from unittest import mock
        export, _ = toy_export()
        fake = types.ModuleType("model.latents.decode_any")
        fake.load_decoder = lambda run_dir: "net"
        fake.decode_boxes = lambda net, z: fake_decode(z)
        with tempfile.TemporaryDirectory() as d:
            run = os.path.join(d, "run")
            os.makedirs(run)
            with open(os.path.join(run, "loaded_videos.json"), "w") as f:
                json.dump({"video_ids": ["a", "b", "c"], "split_info": {
                    "clips": {"train": 2, "val": 1, "test": 0},
                    "val_clips": ["b"], "test_clips": []}}, f)
            exp = os.path.join(d, "export.npz")
            np.savez(exp, **export)
            plans = os.path.join(d, "plans_se_learned_val.json")
            with open(plans, "w") as f:
                json.dump({"task_splits": ["val"],
                           "records": [record("0", True)]}, f)
            np.savez_compressed(os.path.join(d, "plans_se_learned_val_traces.npz"),
                                **{"0": np.array([[0, 0], [1, 0]], dtype=np.int8)})
            with mock.patch.dict(sys.modules,
                                 {"model.latents.decode_any": fake}):
                pc.main(["check", plans, run, exp])
            out = os.path.join(d, "plans_se_learned_val_checked")
            self.assertTrue(os.path.exists(out + ".json"))
            self.assertTrue(os.path.exists(out + ".md"))
            with open(out + ".json") as f:
                doc = json.load(f)
        self.assertEqual(doc["task_splits"], ["val"])
        self.assertIs(doc["records"][0]["valid"], True)


if __name__ == "__main__":
    unittest.main()
