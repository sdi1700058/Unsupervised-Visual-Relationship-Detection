"""Tests of planner/plan_eval.py on a toy clip."""

import os
import shutil
import tempfile
import unittest

import numpy as np

from metrics import sources
from planner import plan_eval as pe
from planner.pddl.planner import find_fast_downward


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


if __name__ == "__main__":
    unittest.main()
