"""One folder for the VidVRD train clips and the official test clips."""

import importlib.util
import os
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir))
_spec = importlib.util.spec_from_file_location(
    "_official", os.path.join(ROOT, "tools", "datasets",
                              "make_vidvrd_official.py"))
official = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(official)


class TestLinkClips(unittest.TestCase):
    def test_each_clip_links_its_annotation_and_its_frames(self):
        with tempfile.TemporaryDirectory() as root:
            for part, clip in (("train", "a"), ("test", "b")):
                os.makedirs(os.path.join(root, "annotations", part))
                open(os.path.join(root, "annotations", part, clip + ".json"),
                     "w").close()
                os.makedirs(os.path.join(root, "frames_30fps", part, clip))
            out = os.path.join(root, "official")
            n = official.link_clips(root, out, ["a"], ["b"])
            self.assertEqual(n, 2)
            self.assertTrue(os.path.isfile(
                os.path.join(out, "annotations", "b.json")))
            self.assertTrue(os.path.isdir(
                os.path.join(out, "frames_30fps", "a")))

    def test_a_missing_clip_stops_the_tool(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "annotations", "train"))
            os.makedirs(os.path.join(root, "frames_30fps", "train"))
            with self.assertRaises(FileNotFoundError):
                official.link_clips(root, os.path.join(root, "o"), ["a"], [])
