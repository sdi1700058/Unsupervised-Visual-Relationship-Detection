"""Tests of planner/plan_eval.py on a toy clip."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metrics import sources                                    # noqa: E402
from planner import plan_eval as pe                            # noqa: E402
from planner import tasks as pt                                # noqa: E402
from planner.pddl.planner import find_fast_downward            # noqa: E402
from tests.test_planning_tasks import write_split_fixture      # noqa: E402


class HelperTests(unittest.TestCase):
    def test_memorisation_counts_states_and_steps_seen_in_train(self):
        trace = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.int8)
        train_states = {b"\x01\x00"}
        train_steps = {(b"\x00\x00", b"\x01\x00")}
        m = pe.memorisation(trace, train_states, train_steps)
        self.assertEqual((m["states"], m["steps"]), (0.5, 0.5))

    def test_real_changes(self):
        z = np.array([[0], [0], [1], [1], [0]], dtype=np.int8)
        self.assertEqual(pe.real_changes(z, {"row_i": 0, "row_j": 4}), 2)

    def test_start_equal_to_goal_needs_no_planner(self):
        z = np.zeros((2, 3), dtype=np.int8)
        r = pe.plan_task(z, {"row_i": 0, "row_j": 1}, [], "blind", "/nonexistent",
                         "1m", "1G")
        self.assertEqual((r["found"], r["reason"], r["plan"]), (True, "start_is_goal", []))


@unittest.skipUnless(find_fast_downward(), "Fast Downward is not built")
class RunTests(unittest.TestCase):
    def test_a_toy_run_writes_records_and_traces(self):
        tmp = tempfile.mkdtemp()
        try:
            f = ["a/%06d" % t for t in range(6)] + ["b/%06d" % t for t in range(6)]
            z = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0]] * 2,
                         dtype=np.int8)
            split = np.array(["train"] * 6 + ["test"] * 6)
            docs = {"a": {}, "b": {}}
            res = pe.run("vidvrd", z, f, split, docs, None, None,
                         ("weakest_train",), ("blind",), tmp, "60s", "2G",
                         per_rule=2, seed=0, ks=(2,))
            self.assertTrue(res["records"])
            r = res["records"][0]
            for key in ("rule", "setup", "planner", "found", "reason",
                        "plan_length", "real_changes", "memorisation"):
                self.assertIn(key, r)
            self.assertIn("| rule |", pe.table(res))
        finally:
            shutil.rmtree(tmp)

    def test_a_task_file_gives_every_source_the_same_tasks(self):
        from planner import tasks as pt
        tmp = tempfile.mkdtemp()
        try:
            f = ["a/%06d" % t for t in range(6)] + ["b/%06d" % t for t in range(6)]
            split = np.array(["train"] * 6 + ["test"] * 6)
            docs = {"a": {}, "b": {}}
            by_rule = pt.all_tasks("vidvrd", f, None, None, None, docs, ["b"],
                                   per_rule=2, ks=(2,))
            path = os.path.join(tmp, "tasks.json")
            pt.write_task_file(path, by_rule, seed=0)
            keys = []
            for z in (np.zeros((12, 2), dtype=np.int8),
                      np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0]] * 2,
                               dtype=np.int8)):
                res = pe.run("vidvrd", z, f, split, docs, None, None,
                             ("weakest_train",), ("blind",), tmp, "60s", "2G",
                             task_file=path)
                keys.append(sorted((r["rule"], r["clip"], r["i"], r["j"])
                                   for r in res["records"]))
            self.assertEqual(keys[0], keys[1])
            self.assertTrue(keys[0])
        finally:
            shutil.rmtree(tmp)

    def test_the_table_counts_a_start_equal_to_goal_apart(self):
        res = {"records": [
            dict(rule="r", setup="s", planner="blind", found=True,
                 reason="start_is_goal", seconds=0.0, plan_length=0,
                 real_changes=0, memorisation={"states": None}, search_seconds=0.0, cost=0),
            dict(rule="r", setup="s", planner="blind", found=True,
                 reason="found", seconds=1.0, plan_length=2,
                 real_changes=1, memorisation={"states": 1.0}, search_seconds=1.0, cost=2)]}
        self.assertIn("| r | s | blind | 2 | 0.50 | 1 |", pe.table(res))

    def test_the_paper_line_counts_a_start_equal_to_goal_apart(self):
        res = {"records": [
            dict(rule="r", setup="ama1_all", planner="blind", found=True,
                 reason="start_is_goal", seconds=0.0, plan_length=0,
                 real_changes=0, memorisation={"states": None}, search_seconds=0.0, cost=0),
            dict(rule="r", setup="ama1_all", planner="blind", found=False,
                 reason="out_of_time", seconds=60.0, plan_length=0,
                 real_changes=1, memorisation={"states": None}, search_seconds=None, cost=None)]}
        self.assertIn("0 of 2 solved, 1 start is goal, mean search time None s, "
                      "mean plan cost None.", pe.table(res))

    def test_gt_values_and_gt_objects_load_and_run(self):
        tmp = tempfile.mkdtemp()
        try:
            f = ["a/%06d" % t for t in range(6)] + ["b/%06d" % t for t in range(6)]
            z = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0]] * 2,
                         dtype=np.int8)
            split = np.array(["train"] * 6 + ["test"] * 6)
            docs = {"a": {}, "b": {}}
            oracle_path = os.path.join(tmp, "oracle.npz")
            boxes = np.ones((12, 2, 4), dtype=np.float32)
            np.savez(oracle_path, latents=z, gt_boxes=boxes, decoded_boxes=boxes,
                    frame_ids=np.array(f), predicates=np.array(["p0"]), num_objs=2)
            for source in sources.GT_SOURCES:
                loaded = sources.load_oracle_source(oracle_path, source, seed=3)
                res = pe.run("vidvrd", loaded["latents"], f, split, docs, None,
                             None, ("weakest_train",), ("blind",), tmp, "60s",
                             "2G", per_rule=2, seed=3, ks=(2,), source=source)
                self.assertTrue(res["records"])
                for r in res["records"]:
                    self.assertEqual(r["source"], source)
                    self.assertEqual(r["seed"], 3)
        finally:
            shutil.rmtree(tmp)

    def test_rules_keep_only_the_named_rules(self):
        tmp = tempfile.mkdtemp()
        try:
            f = ["a/%06d" % t for t in range(6)] + ["b/%06d" % t for t in range(6)]
            z = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0]] * 2,
                         dtype=np.int8)
            split = np.array(["train"] * 6 + ["test"] * 6)
            docs = {"a": {}, "b": {}}
            res = pe.run("vidvrd", z, f, split, docs, None, None,
                         ("weakest_train",), ("blind",), tmp, "60s", "2G",
                         per_rule=2, seed=0, ks=(2, 4), rules=("general_k2",))
            self.assertEqual(set(r["rule"] for r in res["records"]), {"general_k2"})
            self.assertEqual(list(res["tasks"]), ["general_k2"])
            with self.assertRaises(SystemExit):
                pe.run("vidvrd", z, f, split, docs, None, None,
                       ("weakest_train",), ("blind",), tmp, "60s", "2G",
                       per_rule=2, seed=0, ks=(2,), rules=("S1_action",))
        finally:
            shutil.rmtree(tmp)


@unittest.skipUnless(find_fast_downward(), "Fast Downward is not built")
class ClipSetTests(unittest.TestCase):
    """The clip set val plans the validation clips only."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = d.name
        self.fx = write_split_fixture(self.root)
        self.frame_ids = self.fx["frame_ids"]
        self.split = sources.row_split(self.frame_ids,
                                       sources.read_split(self.fx["run"]))
        self.docs = dict((c, {}) for c in ("c%d" % n for n in range(6)))

    def run_val(self, setups=("weakest_train",), **kw):
        return pe.run("vidvrd", self.fx["latents"], self.frame_ids,
                      self.split, self.docs, None, None, setups,
                      ("blind",), self.root, "60s", "2G", per_rule=3, seed=0,
                      ks=(2,), **kw)

    @staticmethod
    def clips_of(res):
        return sorted(set(r["clip"] for r in res["records"]))

    def test_run_with_val_plans_the_val_clips_only(self):
        res = self.run_val(task_splits=("val",))
        self.assertEqual(self.clips_of(res), ["c3", "c4"])
        self.assertEqual(res["task_splits"], ["val"])

    def test_the_old_task_splits_keep_their_clips(self):
        self.assertEqual(self.clips_of(self.run_val(task_splits=("test",))),
                         ["c5"])
        self.assertEqual(
            self.clips_of(self.run_val(task_splits=("test", "val"))),
            ["c3", "c4", "c5"])

    def make_task_file(self, clips):
        path = os.path.join(self.root, "tasks_%s.json" % clips)
        pt.main(["--dataset", "vidvrd", "--export", self.fx["export"],
                 "--run", self.fx["run"], "--oracle", self.fx["oracle"],
                 "--truth", self.fx["truth"], "--out", path, "--per-rule",
                 "3", "--clips", clips])
        return path

    def test_a_task_file_of_val_plans_the_val_clips(self):
        res = self.run_val(task_file=self.make_task_file("val"))
        self.assertEqual(self.clips_of(res), ["c3", "c4"])
        self.assertEqual(res["task_splits"], ["val"])

    def test_a_task_file_of_testval_still_maps_to_test_and_val(self):
        res = self.run_val(task_file=self.make_task_file("testval"))
        self.assertEqual(res["task_splits"], ["test", "val"])

    def main_args(self, clips, tasks_path=None):
        out = os.path.join(self.root, "out_" + clips)
        os.makedirs(out, exist_ok=True)
        args = ["--dataset", "vidvrd", "--export", self.fx["export"],
                "--run", self.fx["run"], "--truth", self.fx["truth"],
                "--out", out, "--setups", "weakest_train", "--planners",
                "blind", "--time-limit", "60s", "--memory-limit", "2G",
                "--per-rule", "3", "--clips", clips]
        if tasks_path:
            args += ["--tasks", tasks_path]
        return out, args

    def test_main_ends_the_file_stem_with_the_clip_set(self):
        for clips in ("test", "testval", "val"):
            out, args = self.main_args(clips)
            pe.main(args)
            self.assertEqual(
                sorted(os.listdir(out)),
                ["plans_vidvrd_learned_%s%s" % (clips, ext)
                 for ext in (".json", ".md", "_traces.npz")] + ["work"])

    def test_main_writes_the_val_clip_set_into_the_records_file(self):
        out, args = self.main_args("val")
        pe.main(args)
        with open(os.path.join(out, "plans_vidvrd_learned_val.json")) as f:
            doc = json.load(f)
        self.assertEqual(doc["task_splits"], ["val"])
        self.assertEqual(sorted(set(r["clip"] for r in doc["records"])),
                         ["c3", "c4"])

    def test_main_stops_when_the_task_file_and_clips_name_other_sets(self):
        val_file = self.make_task_file("val")
        test_file = self.make_task_file("test")
        for clips, path in (("test", val_file), ("val", test_file),
                            ("testval", val_file)):
            out, args = self.main_args(clips, path)
            with self.assertRaises(SystemExit) as stop:
                pe.main(args)
            # The message of the module, not the code 2 of argparse.
            self.assertIn("task file", str(stop.exception.code))

    def test_main_keeps_an_old_pair_of_task_file_and_clips(self):
        out, args = self.main_args("test", self.make_task_file("testval"))
        pe.main(args)
        self.assertTrue(os.path.exists(
            os.path.join(out, "plans_vidvrd_learned_test.json")))

    def fake_run(self):
        """A stand-in for `pe.run` that records its setups and plans nothing."""
        seen = {}

        def run(*args, **kw):
            seen["setups"] = tuple(args[7])
            seen["task_splits"] = kw.get("task_splits")
            return {"records": [], "traces": {}}
        return seen, mock.patch.object(pe, "run", run)

    def test_val_without_setups_takes_the_train_setups_only(self):
        seen, patch = self.fake_run()
        out, args = self.main_args("val")
        i = args.index("--setups")
        del args[i:i + 2]
        with patch:
            pe.main(args)
        self.assertEqual(seen["setups"], ("weakest_train", "ama1_train"))

    def test_the_other_clip_sets_without_setups_take_the_four_setups(self):
        from planner import operators
        for clips in ("test", "testval"):
            seen, patch = self.fake_run()
            out, args = self.main_args(clips)
            i = args.index("--setups")
            del args[i:i + 2]
            with patch:
                pe.main(args)
            self.assertEqual(seen["setups"], tuple(operators.SETUPS), clips)

    def test_val_with_an_all_setup_stops_and_says_why(self):
        for setups in (["weakest_all"], ["ama1_all", "weakest_train"],
                       ["weakest_train", "weakest_all", "ama1_train",
                        "ama1_all"]):
            seen, patch = self.fake_run()
            out, args = self.main_args("val")
            args[args.index("--setups") + 1:args.index("--setups") + 2] = \
                setups
            with patch, self.assertRaises(SystemExit) as stop:
                pe.main(args)
            message = str(stop.exception.code)
            self.assertIn("train clips only", message)
            self.assertIn("test clips", message)
            for setup in setups:
                if setup.endswith("_all"):
                    self.assertIn(setup, message)
            self.assertNotIn("setups", seen)

    def test_val_with_the_train_setups_runs(self):
        seen, patch = self.fake_run()
        out, args = self.main_args("val")
        args[args.index("--setups") + 1:args.index("--setups") + 2] = [
            "weakest_train", "ama1_train"]
        with patch:
            pe.main(args)
        self.assertEqual(seen["setups"], ("weakest_train", "ama1_train"))

    def test_the_old_clip_sets_still_take_an_all_setup(self):
        for clips in ("test", "testval"):
            seen, patch = self.fake_run()
            out, args = self.main_args(clips)
            args[args.index("--setups") + 1:args.index("--setups") + 2] = [
                "weakest_all"]
            with patch:
                pe.main(args)
            self.assertEqual(seen["setups"], ("weakest_all",), clips)

    def test_run_stops_on_val_tasks_with_an_all_setup(self):
        with self.assertRaises(SystemExit) as stop:
            self.run_val(setups=("ama1_all",), task_splits=("val",))
        self.assertIn("train clips only", str(stop.exception.code))
        # A task file of the clip set val counts as val tasks.
        path = self.make_task_file("val")
        with self.assertRaises(SystemExit):
            pe.run("vidvrd", self.fx["latents"], self.frame_ids, self.split,
                   self.docs, None, None, ("weakest_all",), ("blind",),
                   self.root, "60s", "2G", per_rule=3, seed=0, ks=(2,),
                   task_file=path)
        # test and testval tasks keep the all setups.
        res = pe.run("vidvrd", self.fx["latents"], self.frame_ids, self.split,
                     self.docs, None, None, ("weakest_all",), ("blind",),
                     self.root, "60s", "2G", per_rule=3, seed=0, ks=(2,),
                     task_splits=("test", "val"))
        self.assertTrue(res["records"])

    def test_main_takes_a_task_file_of_val_with_clips_val(self):
        out, args = self.main_args("val", self.make_task_file("val"))
        pe.main(args)
        self.assertTrue(os.path.exists(
            os.path.join(out, "plans_vidvrd_learned_val.json")))


if __name__ == "__main__":
    unittest.main()
