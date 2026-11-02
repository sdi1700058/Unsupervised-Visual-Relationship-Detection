"""One oracle export for a dataset, on the rows of a learned export."""

import json
import os
import tempfile
import unittest

import numpy as np

import planner.oracle_source as oracle
from metrics.triplet_eval import letterbox


def _doc(vid, relations, n_frames=4):
    box = {"xmin": 10, "ymin": 20, "xmax": 110, "ymax": 120}
    frames = [[{"tid": t, "bbox": box} for t in (0, 1, 2)] for _ in range(n_frames)]
    return {"video_id": vid, "width": 400, "height": 200,
            "subject/objects": [{"tid": t, "category": "c%d" % t} for t in (0, 1, 2)],
            "trajectories": frames, "relation_instances": relations}


class TestVocabulary(unittest.TestCase):
    def test_the_vocabulary_is_the_sorted_union_of_the_clips(self):
        docs = {"a": _doc("a", [{"predicate": "on", "subject_tid": 0, "object_tid": 1,
                                 "begin_fid": 0, "end_fid": 2}]),
                "b": _doc("b", [{"predicate": "in", "subject_tid": 0, "object_tid": 2,
                                 "begin_fid": 1, "end_fid": 3}]),
                "c": _doc("c", [])}
        self.assertEqual(oracle.dataset_vocabulary(docs), ["in", "on"])


class TestRows(unittest.TestCase):
    def test_rows_follow_the_frame_ids_and_the_boxes_are_letterboxed(self):
        docs = {"a": _doc("a", [{"predicate": "on", "subject_tid": 0, "object_tid": 1,
                                 "begin_fid": 1, "end_fid": 3}]),
                "c": _doc("c", [])}
        lat, boxes = oracle.oracle_rows(docs, ["a/000000", "a/000002", "c/000001"],
                                        ["in", "on"], num_objs=3)
        self.assertEqual(lat.shape, (3, 3 * 2 * 2))
        self.assertEqual(int(lat[0].sum()), 0)
        self.assertEqual(int(lat[1].sum()), 1)
        self.assertEqual(int(lat[2].sum()), 0)
        want = letterbox((10, 20, 110, 120), 400, 200)
        np.testing.assert_array_equal(boxes[1, 0], want)


class TestBuild(unittest.TestCase):
    def test_build_writes_one_export_on_the_learned_rows(self):
        with tempfile.TemporaryDirectory() as d:
            ann = os.path.join(d, "ann")
            os.makedirs(ann)
            for vid, rel in (("a", [{"predicate": "on", "subject_tid": 0, "object_tid": 1,
                                     "begin_fid": 0, "end_fid": 4}]), ("c", [])):
                with open(os.path.join(ann, vid + ".json"), "w") as f:
                    json.dump(_doc(vid, rel), f)
            learned = os.path.join(d, "learned.npz")
            np.savez(learned, frame_ids=np.array(["a/000000", "a/000001", "c/000000"]))
            out = os.path.join(d, "oracle.npz")
            stats = oracle.build(ann, learned, out, num_objs=3)
            z = np.load(out)
            self.assertEqual(stats["rows"], 3)
            self.assertEqual(stats["nonzero_rows"], 2)
            self.assertEqual(list(z["frame_ids"]), ["a/000000", "a/000001", "c/000000"])
            self.assertTrue(np.array_equal(z["gt_boxes"], z["decoded_boxes"]))
            self.assertEqual(str(z["model_name"]), "relation-oracle")

    def test_the_number_of_slots_defaults_to_the_learned_export(self):
        with tempfile.TemporaryDirectory() as d:
            ann = os.path.join(d, "ann")
            os.makedirs(ann)
            with open(os.path.join(ann, "c.json"), "w") as f:
                json.dump(_doc("c", []), f)
            learned = os.path.join(d, "learned.npz")
            np.savez(learned, frame_ids=np.array(["c/000000"]),
                     gt_boxes=np.zeros((1, 2, 4)))
            out = os.path.join(d, "oracle.npz")
            oracle.build(ann, learned, out)
            self.assertEqual(int(np.load(out)["num_objs"]), 2)


if __name__ == "__main__":
    unittest.main()
