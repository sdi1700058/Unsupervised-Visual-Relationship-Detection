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


def write_split_fixture(root, clips=None):
    """A run folder, an export, an oracle export and a truth folder for six
    clips of eight frames: c0 to c2 train, c3 and c4 val, c5 test."""
    import json
    import os
    clips = clips or ["c%d" % n for n in range(6)]
    frame_ids = ["%s/%06d" % (c, t) for c in clips for t in range(8)]
    run = os.path.join(root, "run")
    os.makedirs(run)
    info = {"clips": {"train": 3, "val": 2, "test": 1},
            "val_clips": clips[3:5], "test_clips": clips[5:]}
    with open(os.path.join(run, "loaded_videos.json"), "w") as f:
        json.dump({"video_ids": clips, "split_info": info}, f)
    export = os.path.join(root, "export.npz")
    latents = np.zeros((len(frame_ids), 3), dtype=np.int8)
    latents[:, 0] = (np.arange(len(frame_ids)) // 3) % 2
    np.savez(export, frame_ids=np.array(frame_ids), latents=latents)
    oracle = os.path.join(root, "oracle.npz")
    np.savez(oracle, frame_ids=np.array(frame_ids), latents=latents)
    truth = os.path.join(root, "truth")
    os.makedirs(truth)
    for c in clips:
        with open(os.path.join(truth, c + ".json"), "w") as f:
            json.dump({}, f)
    return {"run": run, "export": export, "oracle": oracle, "truth": truth,
            "frame_ids": frame_ids, "latents": latents}


class ClipSetTests(unittest.TestCase):
    """`--clips val` draws the tasks from the validation clips only."""

    def make(self, clips):
        import json
        import os
        import tempfile
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        fx = write_split_fixture(d.name)
        out = os.path.join(d.name, "tasks.json")
        pt.main(["--dataset", "vidvrd", "--export", fx["export"], "--run",
                 fx["run"], "--oracle", fx["oracle"], "--truth", fx["truth"],
                 "--out", out, "--seed", "3", "--per-rule", "500",
                 "--clips", clips])
        with open(out) as f:
            return json.load(f), fx

    @staticmethod
    def clips_of(doc):
        return sorted(set(t["clip"] for ts in doc["tasks"].values()
                          for t in ts))

    def test_val_draws_the_tasks_from_the_validation_clips_only(self):
        doc, _ = self.make("val")
        self.assertEqual(self.clips_of(doc), ["c3", "c4"])
        self.assertEqual(doc["clips"], "val")
        self.assertEqual(doc["seed"], 3)

    def test_the_old_clip_sets_keep_their_clips(self):
        self.assertEqual(self.clips_of(self.make("test")[0]), ["c5"])
        self.assertEqual(self.clips_of(self.make("testval")[0]),
                         ["c3", "c4", "c5"])

    def test_the_test_tasks_do_not_depend_on_the_val_option(self):
        doc, fx = self.make("test")
        frame_ids = fx["frame_ids"]
        want = pt.all_tasks("vidvrd", frame_ids, fx["latents"], None, None,
                            dict((c, {}) for c in ("c3", "c4", "c5")),
                            ["c5"], seed=3, per_rule=500)
        got = dict((name, [(t["clip"], t["i"], t["j"]) for t in ts])
                   for name, ts in doc["tasks"].items())
        self.assertEqual(got, dict(
            (name, [(t["clip"], t["i"], t["j"]) for t in ts])
            for name, ts in want.items()))

    def test_the_general_tasks_of_val_need_a_change_of_truth(self):
        doc, fx = self.make("val")
        rows = pt.clip_rows(fx["frame_ids"])
        z = fx["latents"]
        for name, ts in doc["tasks"].items():
            if not name.startswith("general"):
                continue
            for t in ts:
                fr = rows[t["clip"]]
                self.assertTrue((z[fr[t["i"]]] != z[fr[t["j"]]]).any())
        # Two val clips of eight frames hold 12 pairs at k = 2. Some pairs
        # have equal latents, so the condition must leave some out.
        self.assertTrue(0 < len(doc["tasks"]["general_k2"]) < 12)

    def test_val_has_no_task_with_a_test_or_train_clip(self):
        doc, _ = self.make("val")
        for ts in doc["tasks"].values():
            for t in ts:
                self.assertNotIn(t["clip"], ("c0", "c1", "c2", "c5"))


if __name__ == "__main__":
    unittest.main()
