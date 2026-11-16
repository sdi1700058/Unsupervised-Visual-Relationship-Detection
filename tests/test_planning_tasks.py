"""Tests of planner/tasks.py."""

import unittest

import numpy as np

from planner import tasks as pt


def ids(clip, n):
    return ["%s/%06d" % (clip, t) for t in range(n)]


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.f = ids("a", 10) + ids("b", 5)
        z = np.zeros((15, 4), dtype=np.int8)
        z[3:, 0] = 1
        self.z = z

    def test_general_needs_two_rows_and_different_latents(self):
        got = pt.general_tasks(self.f, self.z, ["a"], ks=(2,))[2]
        self.assertEqual([(t["i"], t["j"]) for t in got], [(1, 3), (2, 4)])
        self.assertEqual(got[0]["row_i"], 1)
        self.assertEqual(got[0]["k"], 2)

    def test_segment_tasks_take_the_first_and_last_frame_of_each_run(self):
        lab = np.array(["x"] * 4 + ["y"] * 6 + ["z"] * 5)
        got = pt.segment_tasks("S7", self.f, lab, ["a", "b"])
        self.assertEqual([(t["clip"], t["i"], t["j"]) for t in got],
                         [("a", 0, 3), ("a", 4, 9), ("b", 0, 4)])

    def test_whole_clip(self):
        got = pt.whole_clip_tasks("S6", self.f, ["b"])
        self.assertEqual((got[0]["i"], got[0]["j"], got[0]["row_i"]), (0, 4, 10))

    def test_anchor_tasks_need_every_object_boxed(self):
        doc = {"subject/objects": [{"tid": 0}, {"tid": 1}],
               "trajectories": [[{"tid": 0}]] * 2 + [[{"tid": 0}, {"tid": 1}]] * 5
                               + [[{"tid": 1}]] * 3}
        got = pt.anchor_tasks("S1", self.f, {"a": doc}, ["a"])
        self.assertEqual([(t["i"], t["j"]) for t in got], [(2, 6)])

    def test_relation_tasks(self):
        doc = {"relation_instances": [
            {"predicate": "on", "subject_tid": 0, "object_tid": 1,
             "begin_fid": 2, "end_fid": 5},
            {"predicate": "near", "subject_tid": 0, "object_tid": 1,
             "begin_fid": 2, "end_fid": 8}]}
        s4 = pt.relation_tasks("S4", self.f, {"a": doc}, ["a"])
        self.assertEqual(sorted((t["i"], t["j"]) for t in s4), [(2, 7), (4, 7)])
        s8 = pt.relation_tasks("S8", self.f, {"a": doc}, ["a"], segment=True)
        self.assertEqual(sorted((t["i"], t["j"]) for t in s8), [(2, 4), (2, 7)])

    def test_all_tasks_caps_each_rule(self):
        z = np.arange(15 * 4).reshape(15, 4) % 2
        z[:, 0] = np.arange(15) % 2
        got = pt.all_tasks("vidvrd", self.f, z, None, None,
                           {"a": {}, "b": {}}, ["a", "b"], per_rule=3, ks=(1,))
        self.assertEqual(len(got["general_k1"]), 3)
        self.assertIn("S6_whole_clip", got)
        again = pt.all_tasks("vidvrd", self.f, z, None, None,
                             {"a": {}, "b": {}}, ["a", "b"], per_rule=3, ks=(1,))
        self.assertEqual(got, again)

    def test_general_without_latents_takes_every_pair_of_frames(self):
        got = pt.general_tasks(self.f, None, ["a"], ks=(2,))[2]
        self.assertEqual([(t["i"], t["j"]) for t in got],
                         [(i, i + 2) for i in range(8)])

    def test_a_task_file_gives_the_rows_of_each_source(self):
        import os
        import tempfile
        by_rule = pt.all_tasks("vidvrd", self.f, None, None, None,
                               {"a": {}, "b": {}}, ["a", "b"], per_rule=3,
                               ks=(1,))
        other = self.f[10:] + self.f[:10]  # clip b first, rows in frame order
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tasks.json")
            pt.write_task_file(path, by_rule, seed=0)
            got = pt.read_task_file(path, other)
        self.assertEqual(sorted(got), sorted(by_rule))
        for name in by_rule:
            self.assertEqual([(t["clip"], t["i"], t["j"]) for t in got[name]],
                             [(t["clip"], t["i"], t["j"]) for t in by_rule[name]])
            for t in got[name]:
                self.assertEqual(other[t["row_i"]], "%s/%06d" % (t["clip"], t["i"]))
                self.assertEqual(other[t["row_j"]], "%s/%06d" % (t["clip"], t["j"]))

    def test_a_task_file_stops_on_a_missing_frame(self):
        import os
        import tempfile
        by_rule = {"general_k2": pt.general_tasks(self.f, None, ["a"], ks=(2,))[2]}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tasks.json")
            pt.write_task_file(path, by_rule, seed=0)
            with self.assertRaises(SystemExit):
                pt.read_task_file(path, self.f[:5])

    def test_a_task_file_stops_on_a_reversed_task_or_another_dataset(self):
        import json
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tasks.json")
            with open(path, "w") as f:
                json.dump({"dataset": "se", "tasks": {"general_k2": [
                    {"clip": "a", "i": 4, "j": 2}]}}, f)
            with self.assertRaises(SystemExit):
                pt.read_task_file(path, self.f)
            with self.assertRaises(SystemExit):
                pt.read_task_file(path, self.f, dataset="kit")


if __name__ == "__main__":
    unittest.main()
