"""Tests of metrics/action_labels.py on small label files."""

import json
import os
import shutil
import tempfile
import unittest

from metrics import action_labels as al


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root)

    def write(self, rel, text):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        return path

    def test_the_default_folders_sit_under_the_repository_root(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.assertEqual(al.SSV2, os.path.join(root, "data", "video", "ssv2",
                                               "raw"))
        for path in (al.SSV2, al.HAVID_TEMPORAL, al.KIT_LABELS):
            self.assertTrue(os.path.isabs(path), path)
            self.assertTrue(path.startswith(root + os.sep), path)

    def test_se_template_of_each_clip(self):
        self.write("ssv2/train.json", json.dumps([{"id": "7", "template": "Putting [something] onto [something]"}]))
        self.write("ssv2/validation.json", json.dumps([{"id": "9", "template": "Pushing [something]"}]))
        templates = al.se_templates(os.path.join(self.root, "ssv2"))
        got = al.se_labels(["7/000000", "7/000001", "9/000000", "5/000000"], templates)
        self.assertEqual(list(got), ["Putting [something] onto [something]"] * 2 + ["Pushing [something]", ""])

    def test_havid_primitive_task_and_atomic_actions(self):
        self.write("t/view0_lh_pt/temporal_timestamps/S01A02I01_view0_lh_pt_temporal.txt",
                   "0 4 null\n5 9 pabc\n10 14 iabc\n")
        self.write("t/view0_lh_aa/temporal_timestamps/S01A02I01_view0_lh_aa_temporal.txt",
                   "5 6 ack\n7 9 gck\n")
        rows = ["S01A02I01M0_pt000005_lh/%06d" % t for t in range(5)]
        pt = al.havid_labels(rows, os.path.join(self.root, "t"), level="pt")
        aa = al.havid_labels(rows, os.path.join(self.root, "t"), level="aa")
        self.assertEqual(list(pt), ["pabc"] * 5)
        self.assertEqual(list(aa), ["ack", "ack", "gck", "gck", "gck"])

    def test_kit_action_of_the_hand_at_each_frame(self):
        self.write("k/subject_2/task_9_x_y/take_3.json",
                   json.dumps({"left_hand": [0, 0, 10, 1, 20, 5, 30],
                               "right_hand": [0, 3, 30]}))
        rows = ["s2_task_9_x_y_take3_c000008_lh/%06d" % t for t in range(4)]
        rows.append("s2_task_9_x_y_take3_c000008_rh/000000")
        got = al.kit_labels(rows, os.path.join(self.root, "k"))
        self.assertEqual(list(got), ["idle", "idle", "approach", "approach", "lift"])

    def test_vidvrd_has_no_labels(self):
        self.assertIsNone(al.labels_for("vidvrd", ["a/000000"]))

    def test_unknown_dataset_stops(self):
        with self.assertRaises(ValueError):
            al.labels_for("other", ["a/000000"])


if __name__ == "__main__":
    unittest.main()
