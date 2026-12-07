#!/usr/bin/env python3
"""Tests for `triplet_eval.py`, the triplet mAP of the four rungs.

Every expected number comes from the published rule or from hand
arithmetic, never from a run of the code under test. The small scenarios
of the roadmap ("Έλεγχος με μικρά σενάρια") are the first class: a toy
clip in the VidVRD form, scored by the official evaluator itself. A test
that needs an evaluator clone skips when `data/deps/eval-src/` is absent.

    PYTHONPATH=. .venv-local/bin/python -m unittest \\
        tests.test_triplet_eval
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

from metrics import triplet_eval as te    # noqa: E402

HAVE_OFFICIAL = os.path.isfile(os.path.join(
    te.EVAL_SRC, te.OFFICIAL["dir"], "evaluation",
    te.OFFICIAL["module"] + ".py"))
HAVE_CROSSCHECK = os.path.isfile(os.path.join(
    te.EVAL_SRC, te.CROSSCHECK["dir"], "evaluation",
    te.CROSSCHECK["module"] + ".py"))
NEED_OFFICIAL = unittest.skipUnless(HAVE_OFFICIAL, "no official clone")
NEED_BOTH = unittest.skipUnless(HAVE_OFFICIAL and HAVE_CROSSCHECK,
                                "no evaluator clones")
try:
    import matplotlib  # noqa: F401
    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False

HAND = (0, 0, 19, 19)
CUP = (30, 30, 39, 39)


def _inst(triplet, duration, sub=HAND, obj=CUP, score=None):
    """One relation instance with constant boxes over its duration."""
    n = duration[1] - duration[0]
    out = {"triplet": tuple(triplet), "duration": tuple(duration),
           "sub_traj": [tuple(sub)] * n, "obj_traj": [tuple(obj)] * n}
    if score is not None:
        out["score"] = score
    return out


# small scenarios

@NEED_OFFICIAL
class TestSmallScenarios(unittest.TestCase):
    """The official evaluator on toy clips whose answer is known."""

    @classmethod
    def setUpClass(cls):
        cls.evaluate = staticmethod(te.load_evaluator(te.OFFICIAL))

    def official(self, gt, pred, top_returns=200):
        return te.score(self.evaluate, gt, pred, top_returns=top_returns)

    def test_perfect_gives_one(self):
        gt = {"c": [_inst(("hand", "on", "cup"), (2, 6))]}
        pred = {"c": [_inst(("hand", "on", "cup"), (2, 6), score=1.0)]}
        for cut in (200, None):
            got = self.official(gt, pred, cut)
            self.assertEqual(got, {"mAP": 1.0, "R@50": 1.0, "R@100": 1.0,
                                   "P@1": 1.0, "P@5": 1.0, "P@10": 1.0})

    def test_no_prediction_gives_zero(self):
        gt = {"c": [_inst(("hand", "on", "cup"), (2, 6))]}
        got = self.official(gt, {"c": []})
        self.assertEqual(set(got.values()), {0.0})

    def test_a_wrong_predicate_gives_zero(self):
        gt = {"c": [_inst(("hand", "on", "cup"), (2, 6))]}
        pred = {"c": [_inst(("hand", "in", "cup"), (2, 6), score=1.0)]}
        self.assertEqual(self.official(gt, pred)["mAP"], 0.0)

    def test_an_unnamed_model_predicate_gives_zero(self):
        # FOSAE calls its predicates pred_<p> (fol.py:100). Without a name
        # map no predicted triplet equals a true one.
        gt = {"c": [_inst(("hand", "on", "cup"), (2, 6))]}
        pred = {"c": [_inst(("hand", "pred_0", "cup"), (2, 6), score=1.0)]}
        got = self.official(gt, pred)
        self.assertEqual(got["mAP"], 0.0)
        self.assertEqual(got["P@1"], 0.0)

    def test_a_wrong_category_gives_zero(self):
        gt = {"c": [_inst(("hand", "on", "cup"), (2, 6))]}
        pred = {"c": [_inst(("cup", "on", "cup"), (2, 6), score=1.0)]}
        self.assertEqual(self.official(gt, pred)["mAP"], 0.0)

    def test_a_two_frame_prediction_of_a_one_frame_truth_still_hits(self):
        # Constant boxes: vIoU = 1 / 2 = 0.5, and the rule is ov >= 0.5.
        gt = {"c": [_inst(("hand", "on", "cup"), (3, 4))]}
        pred = {"c": [_inst(("hand", "on", "cup"), (3, 5), score=1.0)]}
        self.assertEqual(self.official(gt, pred)["mAP"], 1.0)

    def test_a_three_frame_prediction_of_a_one_frame_truth_misses(self):
        # vIoU = 1 / 3, below 0.5. Tagging ignores time, so P@1 stays 1.
        gt = {"c": [_inst(("hand", "on", "cup"), (3, 4))]}
        pred = {"c": [_inst(("hand", "on", "cup"), (3, 6), score=1.0)]}
        got = self.official(gt, pred)
        self.assertEqual(got["mAP"], 0.0)
        self.assertEqual(got["P@1"], 1.0)

    def test_a_prediction_one_frame_late_misses(self):
        gt = {"c": [_inst(("hand", "on", "cup"), (3, 4))]}
        pred = {"c": [_inst(("hand", "on", "cup"), (4, 5), score=1.0)]}
        self.assertEqual(self.official(gt, pred)["mAP"], 0.0)

    def test_the_cut_of_200_caps_a_clip_of_300_at_two_thirds(self):
        # AP = 200 / 300 under the cut (report B.4, self-check).
        gt = {"c": [_inst(("hand", "p%03d" % i, "cup"), (0, 1))
                    for i in range(300)]}
        pred = {"c": [dict(g, score=1.0) for g in gt["c"]]}
        self.assertEqual(self.official(gt, pred, 200)["mAP"], 0.6667)
        self.assertEqual(self.official(gt, pred, None)["mAP"], 1.0)

    def test_a_clip_with_no_truth_is_skipped(self):
        gt = {"a": [_inst(("hand", "on", "cup"), (2, 6))], "b": []}
        pred = {"a": [_inst(("hand", "on", "cup"), (2, 6), score=1.0)],
                "b": [_inst(("hand", "in", "cup"), (2, 6), score=1.0)]}
        self.assertEqual(self.official(gt, pred)["mAP"], 1.0)

    def test_the_mean_runs_over_clips(self):
        gt = {"a": [_inst(("hand", "on", "cup"), (2, 6))],
              "b": [_inst(("hand", "on", "cup"), (2, 6))]}
        pred = {"a": [_inst(("hand", "on", "cup"), (2, 6), score=1.0)],
                "b": []}
        self.assertEqual(self.official(gt, pred)["mAP"], 0.5)

    def test_clip_aps_gives_the_ap_of_each_clip(self):
        gt = {"a": [_inst(("hand", "on", "cup"), (2, 6))],
              "b": [_inst(("hand", "on", "cup"), (2, 6))], "c": []}
        pred = {"a": [_inst(("hand", "on", "cup"), (2, 6), score=1.0)]}
        got = te.clip_aps(self.evaluate, gt, pred, top_returns=200)
        self.assertEqual(got, {"a": 1.0, "b": 0.0})


# loading the clones

class TestEvaluatorLoading(unittest.TestCase):

    def test_the_stub_makes_tqdm_importable(self):
        te.install_tqdm_stub()
        import tqdm
        self.assertEqual(list(tqdm.tqdm([1, 2])), [1, 2])

    @NEED_BOTH
    def test_both_clones_load_side_by_side(self):
        official = te.load_evaluator(te.OFFICIAL)
        cross = te.load_evaluator(te.CROSSCHECK)
        self.assertIsNot(official, cross)
        self.assertIn("top_returns", official.__code__.co_varnames)
        self.assertNotIn("top_returns", cross.__code__.co_varnames)

    @NEED_BOTH
    def test_the_cross_check_agrees_on_a_perfect_toy(self):
        gt = {"c": [_inst(("hand", "on", "cup"), (2, 6))]}
        pred = {"c": [_inst(("hand", "on", "cup"), (2, 6), score=1.0)]}
        official = te.score(te.load_evaluator(te.OFFICIAL), gt, pred)
        cross = te.score(te.load_evaluator(te.CROSSCHECK), gt, pred)
        self.assertEqual(official, cross)

    @NEED_OFFICIAL
    def test_the_official_clone_sits_at_its_pinned_commit(self):
        evaluate, record = te.pinned_evaluator(te.OFFICIAL)
        self.assertEqual(record["commit"], te.OFFICIAL["commit"])
        self.assertTrue(record["clean"])

    @NEED_OFFICIAL
    def test_a_clone_at_another_commit_is_refused(self):
        spec = dict(te.OFFICIAL, commit="0" * 40)
        with self.assertRaises(SystemExit):
            te.pinned_evaluator(spec)

    def test_a_missing_clone_is_refused(self):
        spec = dict(te.OFFICIAL, dir="no_such_clone")
        with self.assertRaises(SystemExit):
            te.load_evaluator(spec)


# toy rung: data on disk

def _doc(video_id, n_frames=10, relations=((0, 1, "on", 2, 6),)):
    """A clip in the VidVRD form: a big hand (tid 0) and a small cup (tid 1).

    The hand has the larger area, so the slot map puts it in slot 0.
    """
    hand = dict(zip(("xmin", "ymin", "xmax", "ymax"), HAND))
    cup = dict(zip(("xmin", "ymin", "xmax", "ymax"), CUP))
    return {
        "video_id": video_id, "width": 640, "height": 360,
        "subject/objects": [{"tid": 0, "category": "hand"},
                            {"tid": 1, "category": "cup"}],
        "trajectories": [[{"tid": 0, "bbox": dict(hand)},
                          {"tid": 1, "bbox": dict(cup)}]
                         for _ in range(n_frames)],
        "relation_instances": [
            {"subject_tid": s, "object_tid": o, "predicate": p,
             "begin_fid": b, "end_fid": e}
            for s, o, p, b, e in relations],
    }


def _rows(n_frames=10, on_frames=range(2, 6)):
    """Export rows of one toy clip: U = 2 units, P = 2 predicates.

    Unit 0 binds slots (0, 1) and switches predicate 0 on at `on_frames`.
    Unit 1 binds slots (1, 0) and never switches a bit on.
    """
    latents = np.zeros((n_frames, 4), dtype=np.int8)
    for t in on_frames:
        latents[t, 0] = 1
    bindings = np.zeros((n_frames, 2, 2), dtype=np.int32)
    bindings[:, 0] = (0, 1)
    bindings[:, 1] = (1, 0)
    boxes = np.zeros((n_frames, 3, 4), dtype=np.float32)
    boxes[:, 0] = te.letterbox(HAND, 640, 360)
    boxes[:, 1] = te.letterbox(CUP, 640, 360)
    return latents, bindings, boxes


def _toy_rung(root, train=("t1", "t2", "t3"), val=("v1",), test=("s1",)):
    """Write a toy export, truth directory and split file. Return the spec."""
    truth = os.path.join(root, "truth")
    os.makedirs(truth)
    clips = list(train) + list(val) + list(test)
    ids, lat, bind, box = [], [], [], []
    for clip in clips:
        with open(os.path.join(truth, clip + ".json"), "w") as f:
            json.dump(_doc(clip), f)
        latents, bindings, boxes = _rows()
        ids += ["%s/%06d" % (clip, t) for t in range(len(latents))]
        lat.append(latents)
        bind.append(bindings)
        box.append(boxes)
    order = np.random.RandomState(0).permutation(len(ids))
    export = os.path.join(root, "toy_latents.npz")
    np.savez(export, latents=np.vstack(lat)[order],
             bindings=np.vstack(bind)[order], gt_boxes=np.vstack(box)[order],
             frame_ids=np.array(ids)[order], U=2, A=2, P=2, n_bits=4,
             model_name="toy")
    split = os.path.join(root, "loaded_videos.json")
    with open(split, "w") as f:
        json.dump({"video_ids": clips, "split_info": {
            "clips": {"train": len(train), "val": len(val),
                      "test": len(test)},
            "val_clips": list(val), "test_clips": list(test)}}, f)
    return {"name": "se", "export": export, "truth": truth, "split": split}


# truth reader and predictors

class TestCopiedTruthAndPredictors(unittest.TestCase):

    def test_the_triplet_uses_category_names(self):
        insts = te.relation_instances(_doc("a"))
        self.assertEqual(insts[0]["triplet"], ("hand", "on", "cup"))
        self.assertEqual(insts[0]["duration"], (2, 6))
        self.assertEqual(len(insts[0]["sub_traj"]), 4)

    def test_an_instance_with_a_missing_box_drops(self):
        doc = _doc("a")
        doc["trajectories"][3] = doc["trajectories"][3][:1]
        self.assertEqual(te.relation_instances(doc), [])

    def test_perfect_returns_the_truth_with_score_one(self):
        insts = te.relation_instances(_doc("a"))
        pred = te.perfect_predictions(insts)
        self.assertEqual(pred[0]["score"], 1.0)
        self.assertEqual(pred[0]["triplet"], insts[0]["triplet"])

    def test_frequency_ranks_the_predicates_of_the_train_clips(self):
        prior = te.TripletPrior()
        prior.count(_doc("a", relations=((0, 1, "on", 0, 2),
                                         (0, 1, "on", 4, 6),
                                         (0, 1, "in", 0, 2))))
        pred = te.frequency_predictions(_doc("b"), prior, top_k=10)
        hand_first = [p for p in pred if p["triplet"][0] == "hand"]
        self.assertEqual([p["triplet"][1] for p in hand_first], ["on", "in"])
        self.assertEqual(hand_first[0]["score"], 2.0)
        self.assertEqual(hand_first[0]["duration"], (0, 10))


# split, export and slots

class TestSplitExportSlots(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.spec = _toy_rung(self.tmp)

    def test_the_train_clips_are_the_rest_of_video_ids(self):
        split = te.read_split(self.spec["split"])
        self.assertEqual(split, {"train": ["t1", "t2", "t3"],
                                 "val": ["v1"], "test": ["s1"]})

    def test_a_train_count_that_disagrees_stops_the_run(self):
        with open(self.spec["split"]) as f:
            doc = json.load(f)
        doc["split_info"]["clips"]["train"] = 2
        with open(self.spec["split"], "w") as f:
            json.dump(doc, f)
        with self.assertRaises(SystemExit):
            te.read_split(self.spec["split"])

    def test_the_export_is_cut_into_clips_in_frame_order(self):
        export = te.read_export(self.spec["export"])
        self.assertEqual(export["P"], 2)
        self.assertEqual(sorted(export["clips"]),
                         ["s1", "t1", "t2", "t3", "v1"])
        clip = export["clips"]["s1"]
        self.assertEqual(clip["frames"].tolist(), list(range(10)))
        self.assertEqual(clip["latents"][:, 0].tolist(),
                         [0, 0, 1, 1, 1, 1, 0, 0, 0, 0])

    def test_the_larger_track_takes_slot_zero(self):
        self.assertEqual(te.track_of_slot(_doc("a"), 3), {0: 0, 1: 1})

    def test_letterbox_of_a_full_640_by_360_frame(self):
        # s = 0.46875 and the bars are 15.625 high: hand arithmetic.
        self.assertEqual(te.letterbox((0, 0, 639, 359), 640, 360),
                         (0, 16, 299, 184))

    def test_the_slot_check_finds_a_moved_box(self):
        clip = te.read_export(self.spec["export"])["clips"]["s1"]
        self.assertEqual(te.slot_box_mismatches(_doc("s1"), clip, 3), (20, 0))
        clip["gt_boxes"][4, 1] += 5
        self.assertEqual(te.slot_box_mismatches(_doc("s1"), clip, 3), (20, 1))


# the probe

class TestRelationCounts(unittest.TestCase):

    def test_counts_follow_bindings_and_bits(self):
        # U = 3, P = 2. Units 0 and 1 bind (0, 1) with predicate 0 on.
        # Unit 2 binds (1, 0) with predicate 1 on.
        latents = np.array([[1, 0, 1, 0, 0, 1]])
        bindings = np.array([[[0, 1], [0, 1], [1, 0]]])
        F = te.relation_counts(latents, bindings, 2, 3)
        self.assertEqual(F.shape, (1, 3, 3, 2))
        self.assertEqual(F[0, 0, 1].tolist(), [2.0, 0.0])
        self.assertEqual(F[0, 1, 0].tolist(), [0.0, 1.0])
        self.assertEqual(F.sum(), 3.0)


class TestProbeRows(unittest.TestCase):

    def setUp(self):
        latents, bindings, boxes = _rows()
        self.clip = {"frames": np.arange(10), "latents": latents,
                     "bindings": bindings, "gt_boxes": boxes}

    def test_one_row_for_each_frame_and_ordered_pair(self):
        keys, X, Y = te.probe_rows(_doc("a"), self.clip, 2, ["in", "on"], 3)
        self.assertEqual(len(keys), 20)
        self.assertEqual(keys[0], (0, 0, 1))
        self.assertEqual(keys[1], (0, 1, 0))
        self.assertEqual(X.shape, (20, 2))
        self.assertEqual(Y.shape, (20, 2))

    def test_targets_mark_the_true_frames_of_the_pair(self):
        keys, X, Y = te.probe_rows(_doc("a"), self.clip, 2, ["in", "on"], 3)
        on = [keys[i] for i in range(len(keys)) if Y[i, 1] == 1]
        self.assertEqual(on, [(t, 0, 1) for t in range(2, 6)])
        self.assertEqual(Y[:, 0].sum(), 0)

    def test_a_frame_where_one_track_has_no_box_has_no_row(self):
        doc = _doc("a")
        doc["trajectories"][7] = doc["trajectories"][7][:1]
        keys, _, _ = te.probe_rows(doc, self.clip, 2, None, 3)
        self.assertEqual(len(keys), 18)
        self.assertNotIn(7, [k[0] for k in keys])


class TestReadouts(unittest.TestCase):

    def test_one_to_one_names_the_predicate_by_its_agreement(self):
        X = np.array([[1, 0], [1, 0], [1, 0], [0, 0]])
        Y = np.array([[0, 1], [0, 1], [1, 0], [0, 0]])
        names, agreement = te.one_to_one(X, Y)
        self.assertEqual(names.tolist(), [1, -1])
        self.assertAlmostEqual(agreement[0], 2.0 / 3.0)
        self.assertEqual(agreement[1], 0.0)

    def test_one_to_one_breaks_a_tie_by_vocabulary_order(self):
        names, _ = te.one_to_one(np.array([[1], [1]]),
                                 np.array([[0, 1], [1, 0]]))
        self.assertEqual(names.tolist(), [0])

    def test_one_to_one_scores_take_the_best_agreement(self):
        scores, thresholds = te.one_to_one_scores(
            np.array([[1, 1], [0, 1], [0, 0]]), np.array([1, 1]),
            np.array([0.4, 0.7]), 2)
        self.assertEqual(scores.tolist(), [[0, 0.7], [0, 0.7], [0, 0]])
        self.assertTrue(np.all(thresholds > 0))

    def test_the_ridge_threshold_matches_the_train_prevalence(self):
        X = np.array([[0.0], [0.0], [1.0], [1.0], [0.0], [1.0]])
        Y = np.array([[0.0], [0.0], [1.0], [1.0], [0.0], [0.0]])
        scores, thresholds = te.ridge_readout(X, Y, np.array([[1.0], [0.0]]))
        train = te.ridge_probe_multi(X, Y, X)
        self.assertAlmostEqual(thresholds[0], np.sort(train[:, 0])[-2], 8)
        self.assertGreaterEqual(scores[0, 0], thresholds[0])
        self.assertLess(scores[1, 0], thresholds[0])

    def test_ridge_scores_are_rounded_to_nine_decimals(self):
        X = np.random.RandomState(0).rand(50, 3)
        Y = (X[:, :1] > 0.5).astype(float)
        scores, thresholds = te.ridge_readout(X, Y, X[:5])
        self.assertTrue(np.array_equal(scores, np.round(scores, 9)))
        self.assertEqual(thresholds[0], np.round(thresholds[0], 9))

    def test_a_name_with_no_train_row_is_never_on(self):
        _, thresholds = te.ridge_readout(np.ones((3, 1)), np.zeros((3, 1)),
                                         np.ones((1, 1)))
        self.assertTrue(np.isinf(thresholds[0]))


class TestFramesToInstances(unittest.TestCase):

    def test_consecutive_frames_give_one_instance(self):
        keys = [(t, 0, 1) for t in range(10)]
        scores = np.zeros((10, 1))
        scores[2:6, 0] = [0.2, 0.4, 0.6, 0.8]
        out = te.frames_to_instances(_doc("a"), keys, scores, [0.1], ["on"])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["triplet"], ("hand", "on", "cup"))
        self.assertEqual(out[0]["duration"], (2, 6))
        self.assertAlmostEqual(out[0]["score"], 0.5)
        self.assertEqual(out[0]["sub_traj"], [HAND] * 4)
        self.assertEqual(out[0]["obj_traj"], [CUP] * 4)

    def test_a_gap_gives_two_instances_high_score_first(self):
        keys = [(t, 0, 1) for t in range(10)]
        scores = np.zeros((10, 1))
        scores[[1, 2, 6], 0] = [0.3, 0.3, 0.9]
        out = te.frames_to_instances(_doc("a"), keys, scores, [0.1], ["on"])
        self.assertEqual([o["duration"] for o in out], [(6, 7), (1, 3)])

    def test_the_cap_keeps_the_best_instances(self):
        keys = [(t, 0, 1) for t in range(10)]
        scores = np.zeros((10, 1))
        scores[[0, 2, 4, 6], 0] = [0.1, 0.4, 0.3, 0.2]
        out = te.frames_to_instances(_doc("a"), keys, scores, [0.05], ["on"],
                                     max_per_video=2)
        self.assertEqual([o["duration"] for o in out], [(2, 3), (4, 5)])


class TestProbePredictions(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        spec = _toy_rung(tmp)
        self.spec_export = spec["export"]
        self.split = te.read_split(spec["split"])
        self.export = te.read_export(spec["export"])
        self.docs = dict((c, _doc(c)) for c in self.export["clips"])

    def test_the_routes_recover_the_true_instance(self):
        for route in ("ridge", "m1_cv", "m1_fit", "one_to_one"):
            pred, diag = te.probe_predictions(self.docs, self.export,
                                              self.split, ["on"], route)
            self.assertEqual(sorted(pred), ["s1", "v1"])
            self.assertEqual(len(pred["s1"]), 1, route)
            self.assertEqual(pred["s1"][0]["triplet"], ("hand", "on", "cup"))
            self.assertEqual(pred["s1"][0]["duration"], (2, 6))
            self.assertEqual(diag["train_rows"], 60)
            self.assertEqual(diag["train_positives"], {"on": 12})

    def test_m1_fit_fits_on_the_test_clips_only(self):
        # The val clip holds "in" where the test clip holds "on". A fit on
        # the test and val clips ties, and the tie goes to "in".
        self.docs["v1"] = _doc("v1", relations=((0, 1, "in", 2, 6),))
        _, diag = te.probe_predictions(self.docs, self.export, self.split,
                                       ["in", "on"], "m1_fit")
        self.assertEqual(diag["map"]["0"], "on")
        self.assertEqual(diag["agreement"]["0"], 1.0)

    def test_the_m1_map_is_in_the_diagnostics(self):
        _, diag = te.probe_predictions(self.docs, self.export, self.split,
                                       ["on"], "m1_cv")
        self.assertEqual(diag["map"], {"0": "on", "1": None})
        self.assertEqual(diag["agreement"]["0"], 1.0)

    def test_fosae_names_keep_the_numbered_names(self):
        pred, _ = te.probe_predictions(self.docs, self.export, self.split,
                                       ["on"], "fosae_names")
        names = set(p["triplet"][1] for c in pred for p in pred[c])
        self.assertTrue(names)
        self.assertTrue(all(n.startswith("pred_") for n in names))

    def test_the_export_gives_n(self):
        self.assertEqual(self.export["N"],
                         np.load(self.spec_export)["gt_boxes"].shape[1])

    def test_an_unknown_route_is_refused(self):
        with self.assertRaises(ValueError):
            te.probe_predictions(self.docs, self.export, self.split, ["on"],
                                 "vlm")


class TestOneToOneAssignment(unittest.TestCase):

    def test_each_name_goes_to_at_most_one_predicate(self):
        X = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=float)
        Y = np.array([[1, 0], [1, 0], [0, 1]], dtype=float)
        names, agreement = te.one_to_one_assignment(X, Y)
        self.assertEqual(sorted(v for v in names if v >= 0), [0, 1])
        self.assertEqual(names[2], 1)
        self.assertEqual(agreement[2], 1.0)


class TestJaccardAssignment(unittest.TestCase):
    """The one-to-one map of the report of 15/09 (interface C6): the
    Hungarian method on the Jaccard index of predicate and true name, not
    on the raw count of `one_to_one_assignment`.
    """

    def test_the_jaccard_map_differs_from_the_count_map(self):
        # 8 rows, two predicates (the columns of X) and two true names, "in"
        # and "on" (the columns of Y). The raw count favours predicate 0
        # with "on" (4 rows against 1 for "in"), so the count map pairs
        # predicate 0 with "on" and predicate 1 with "in".
        #
        # The Jaccard index swaps the pairing. Predicate 0 is on in 7 of
        # the 8 rows: its Jaccard index is 1 / 8 with "in" and 4 / 7 with
        # "on". Predicate 1 is on in 3 rows: its Jaccard index is 1 / 4
        # with "in" and 3 / 4 with "on". The pair (predicate 0, "in") and
        # (predicate 1, "on") totals 1 / 8 + 3 / 4 = 0.875, above 4 / 7 +
        # 1 / 4 = 0.821 for the swap. So the Jaccard map names predicate 0
        # "in" and predicate 1 "on": predicate 1's near-perfect fit for
        # "on" outweighs predicate 0's own closer raw fit for it.
        X = np.array([[1, 1], [1, 0], [1, 0], [1, 0], [1, 1], [1, 0],
                     [1, 1], [0, 0]])
        Y = np.array([[0, 1], [0, 0], [0, 1], [0, 0], [1, 1], [0, 0],
                     [0, 1], [1, 0]])
        count_names, _ = te.one_to_one_assignment(X, Y)
        jaccard_names, jaccard_agreement = te.jaccard_assignment(X, Y)
        self.assertEqual(count_names.tolist(), [1, 0])
        self.assertEqual(jaccard_names.tolist(), [0, 1])
        self.assertAlmostEqual(jaccard_agreement[0], 1.0 / 8.0)
        self.assertAlmostEqual(jaccard_agreement[1], 3.0 / 4.0)

    def test_a_predicate_past_the_names_makes_no_prediction(self):
        # Three predicates, two true names. The third predicate never
        # coincides with a true name, so it gets no partner.
        X = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0],
                     [0, 0, 1]])
        Y = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, 0]])
        names, agreement = te.jaccard_assignment(X, Y)
        self.assertEqual(names.tolist(), [0, 1, -1])
        self.assertEqual(agreement[2], 0.0)

    def test_a_predicate_with_jaccard_zero_to_its_only_partner_gets_none(self):
        X = np.array([[1], [1]])
        Y = np.array([[0], [0]])
        names, agreement = te.jaccard_assignment(X, Y)
        self.assertEqual(names.tolist(), [-1])
        self.assertEqual(agreement.tolist(), [0.0])


# the fact predictor (interface C2)

def _fact_export(root, clips, n_frames=10, num_objs=3, vocab=("on",),
                 bit=1, on_frames=range(2, 6)):
    """A fact-space export, the layout of `planner/oracle_source.py`: one
    bit for each frame, ordered slot pair and predicate. Slot 0 is the
    subject, slot 1 the object, as `track_of_slot` gives `_doc`."""
    from planner.relation_oracle import _pair_index
    pairs = _pair_index(num_objs)
    width = len(pairs) * len(vocab)
    latents = np.zeros((n_frames, width), dtype=np.int8)
    col = pairs[(0, 1)] * len(vocab)
    for t in on_frames:
        latents[t, col] = bit
    ids, lat = [], []
    for clip in clips:
        ids += ["%s/%06d" % (clip, t) for t in range(n_frames)]
        lat.append(latents)
    path = os.path.join(root, "fact.npz")
    np.savez(path, latents=np.vstack(lat),
             frame_ids=np.array(ids), predicates=np.array(vocab),
             num_objs=num_objs)
    return path


class TestFactRows(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_read_fact_export_cuts_the_rows_into_clips(self):
        path = _fact_export(self.tmp, ["a", "b"])
        export = te.read_fact_export(path)
        self.assertEqual(export["vocabulary"], ["on"])
        self.assertEqual(export["num_objs"], 3)
        self.assertEqual(sorted(export["clips"]), ["a", "b"])
        self.assertEqual(export["clips"]["a"]["frames"].tolist(),
                         list(range(10)))
        self.assertEqual(export["clips"]["a"]["latents"][:, 0].tolist(),
                         [0, 0, 1, 1, 1, 1, 0, 0, 0, 0])

    def test_fact_rows_follow_the_rule_of_probe_rows(self):
        path = _fact_export(self.tmp, ["a"])
        export = te.read_fact_export(path)
        keys, scores = te.fact_rows(_doc("a"), export["clips"]["a"],
                                    export["vocabulary"],
                                    export["num_objs"])
        self.assertEqual(len(keys), 20)   # 10 frames, 2 ordered pairs
        self.assertEqual(keys[0], (0, 0, 1))
        self.assertEqual(keys[1], (0, 1, 0))
        on = [k for k, s in zip(keys, scores) if s[0] == 1.0]
        self.assertEqual(on, [(t, 0, 1) for t in range(2, 6)])

    def test_a_latents_width_that_disagrees_with_num_objs_stops_the_run(
            self):
        # fix round 1, T2-m: the width check of read_fact_export.
        path = os.path.join(self.tmp, "bad.npz")
        np.savez(path, latents=np.zeros((3, 5), dtype=np.int8),
                frame_ids=np.array(["a/000000", "a/000001", "a/000002"]),
                predicates=np.array(["on"]), num_objs=3)
        # 3 objects, 1 predicate: width must be 3 * 2 * 1 = 6, not 5.
        with self.assertRaises(SystemExit):
            te.read_fact_export(path)

    def test_a_missing_held_clip_stops_the_run_not_a_keyerror(self):
        # fix round 1, T2-m: a held clip absent from the export stops the
        # run with SystemExit, the method of a learned export, not
        # KeyError.
        path = _fact_export(self.tmp, ["a"])
        export = te.read_fact_export(path)
        with self.assertRaises(SystemExit):
            te.fact_predictions({"a": _doc("a"), "b": _doc("b")}, export,
                                ["a", "b"])


@NEED_OFFICIAL
class TestFactPredictor(unittest.TestCase):
    """Section 4 of the random-baselines design: predicate v is on at a row
    when its bit is 1, score 1.0, threshold 0.5."""

    @classmethod
    def setUpClass(cls):
        cls.evaluate = staticmethod(te.load_evaluator(te.OFFICIAL))

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_the_fact_predictor_gives_map_one_on_a_known_clip(self):
        doc = _doc("a")
        path = _fact_export(self.tmp, ["a"])
        export = te.read_fact_export(path)
        pred = te.fact_predictions({"a": doc}, export, ["a"])
        gt = {"a": te.relation_instances(doc)}
        got = te.score(self.evaluate, gt, pred, top_returns=200)
        self.assertEqual(got["mAP"], 1.0)

    def test_every_bit_flipped_to_zero_makes_no_prediction_and_map_zero(
            self):
        doc = _doc("a")
        path = _fact_export(self.tmp, ["a"], bit=0)
        export = te.read_fact_export(path)
        pred = te.fact_predictions({"a": doc}, export, ["a"])
        self.assertEqual(pred["a"], [])
        gt = {"a": te.relation_instances(doc)}
        got = te.score(self.evaluate, gt, pred, top_returns=200)
        self.assertEqual(got["mAP"], 0.0)

    def test_n_clips_counts_only_the_clips_with_a_true_instance(self):
        # fix round 1, T2-I1: a held clip with no true instance must not
        # count in "n_clips", the convention of run_dataset's rows
        # ("n_clips": len(scored), not len(members)).
        doc_a = _doc("a")
        doc_b = _doc("b", relations=())
        docs = {"a": doc_a, "b": doc_b}
        split = {"train": [], "val": [], "test": ["a", "b"]}
        truth = {"a": te.relation_instances(doc_a),
                "b": te.relation_instances(doc_b)}
        self.assertEqual(truth["b"], [])
        export = te.read_fact_export(_fact_export(self.tmp, ["a", "b"]))
        block = te.fact_block(docs, truth, split, self.evaluate, export)
        self.assertEqual(block["test"]["n_clips"], 1)
        self.assertEqual(block["testval"]["n_clips"], 1)
        # n_instances still counts every held clip, the rows' convention.
        self.assertEqual(block["test"]["n_instances"], 1)


@NEED_BOTH
class TestFactExportCLI(unittest.TestCase):
    """`--fact-export` (with `--run`) adds the `fact` and `fact_check` keys
    to the metrics file, beside the unchanged predictor rows."""

    def test_fact_export_writes_the_fact_and_fact_check_keys(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        spec = _toy_rung(tmp)
        out = os.path.join(tmp, "out")
        path = _fact_export(tmp, ["s1", "v1"])
        metrics = te.run_dataset(spec, out, te.pinned_evaluator(te.OFFICIAL),
                                 fact_export_path=path)
        for key in ("fact", "fact_check"):
            self.assertIn(key, metrics)
            self.assertIn("test", metrics[key])
            self.assertIn("testval", metrics[key])
            self.assertEqual(metrics[key]["test"]["official"]["mAP"], 1.0)
        with open(os.path.join(out, "metrics_se.json")) as f:
            m = json.load(f)
        self.assertIn("fact", m)
        self.assertIn("fact_check", m)
        # the old routes keep their values
        self.assertEqual(te._row(metrics, "test", "perfect")
                         ["official"]["mAP"], 1.0)

    def test_fact_export_without_run_is_refused_on_the_command_line(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        with self.assertRaises(SystemExit):
            te.main(["--dataset", "se", "--out", tmp,
                    "--fact-export", os.path.join(tmp, "fact.npz")])


class TestDatasetSpec(unittest.TestCase):

    def test_an_export_and_a_run_give_the_split_of_the_run(self):
        spec = te.dataset_spec("se", export="/x/e.npz", run="/r/run")
        self.assertEqual(spec["export"], "/x/e.npz")
        self.assertEqual(spec["split"], "/r/run/loaded_videos.json")

    def test_an_export_without_a_run_stops(self):
        with self.assertRaises(SystemExit):
            te.dataset_spec("se", export="/x/e.npz")

    def test_a_run_without_an_export_stops(self):
        with self.assertRaises(SystemExit):
            te.dataset_spec("se", run="/r/run")

    def test_a_vidvrd_export_takes_the_official_truth(self):
        spec = te.dataset_spec("vidvrd", root="/root", export="/x/e.npz",
                               run="/r/run")
        self.assertEqual(spec["truth"],
                         "/root/data/video/vidvrd/official/annotations")
        spec = te.dataset_spec("vidvrd", root="/root", export="/x/e.npz",
                               run="/r/run", truth="t")
        self.assertEqual(spec["truth"], "/root/t")


# the whole run

@NEED_BOTH
class TestRunDataset(unittest.TestCase):
    """The toy rung end to end, through both evaluator clones."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.spec = _toy_rung(cls.tmp)
        cls.out = os.path.join(cls.tmp, "out")
        cls.metrics = te.run_dataset(cls.spec, cls.out,
                                     te.pinned_evaluator(te.OFFICIAL),
                                     te.pinned_evaluator(te.CROSSCHECK))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def row(self, clipset, predictor):
        return te._row(self.metrics, clipset, predictor)

    def test_the_self_check_passes(self):
        for clipset in te.CLIPSETS:
            check = self.metrics["self_check"][clipset]
            self.assertTrue(check["pass"])
            self.assertEqual(check["perfect_uncut_mAP"], 1.0)
            self.assertEqual(check["perfect_cut_expected"], 1.0)
            self.assertEqual(check["clips_over_200"], 0)

    def test_perfect_and_the_routes_find_the_one_instance(self):
        for predictor in ("perfect", "ridge", "m1_cv", "m1_fit",
                          "one_to_one", "jaccard_1to1"):
            self.assertEqual(self.row("test", predictor)["official"]["mAP"],
                             1.0, predictor)

    def test_jaccard_1to1_is_a_route_and_the_old_routes_keep_their_values(
            self):
        self.assertIn("jaccard_1to1", te.ROUTES)
        with open(os.path.join(self.out, "metrics_se.json")) as f:
            m = json.load(f)
        predictors = set(r["predictor"] for r in m["rows"])
        self.assertIn("jaccard_1to1", predictors)
        for predictor, want in (("perfect", 1.0), ("ridge", 1.0),
                                ("m1_cv", 1.0), ("m1_fit", 1.0),
                                ("one_to_one", 1.0)):
            row = [r for r in m["rows"]
                  if r["clips"] == "test" and r["predictor"] == predictor][0]
            self.assertEqual(row["official"]["mAP"], want, predictor)

    def test_fosae_names_score_zero(self):
        self.assertEqual(self.row("test", "fosae_names")["official"]["mAP"],
                         0.0)

    def test_frequency_misses_on_time_and_ties_on_names(self):
        # Frequency covers frames [0, 10) and the truth [2, 6): vIoU 0.4.
        # Both orders of the pair get "on" with count 3. The tie goes to
        # ("cup", "on", "hand") by name, which is false, so P@1 = 0 and
        # P@5 = 1 / 2.
        got = self.row("test", "frequency")["official"]
        self.assertEqual(got["mAP"], 0.0)
        self.assertEqual(got["P@1"], 0.0)
        self.assertEqual(got["P@5"], 0.5)

    def test_the_cross_check_agrees_with_the_official_numbers(self):
        for predictor in te.PREDICTORS:
            row = self.row("test", predictor)
            self.assertEqual(row["crosscheck"], row["official"], predictor)

    def test_the_second_row_holds_test_and_validation_clips(self):
        self.assertEqual(self.row("test", "perfect")["n_clips"], 1)
        self.assertEqual(self.row("testval", "perfect")["n_clips"], 2)
        self.assertEqual(self.row("testval", "perfect")["clip_ap"],
                         {"s1": 1.0, "v1": 1.0})

    def test_the_prediction_files_have_the_official_form(self):
        for predictor in te.PREDICTORS:
            path = os.path.join(self.out,
                                "predictions_se_%s.json" % predictor)
            with open(path) as f:
                doc = json.load(f)
            self.assertEqual(doc["version"], "VERSION 1.0")
            self.assertEqual(sorted(doc["results"]), ["s1", "v1"])
            self.assertFalse(doc["external_data"]["used"])

    def test_the_metrics_file_records_the_run(self):
        with open(os.path.join(self.out, "metrics_se.json")) as f:
            m = json.load(f)
        self.assertEqual(m["clips"], {"train": 3, "val": 1, "test": 1})
        self.assertEqual(m["evaluator"]["commit"], te.OFFICIAL["commit"])
        self.assertEqual(m["crosscheck"]["commit"], te.CROSSCHECK["commit"])
        self.assertEqual(m["slot_boxes"],
                         {"checked": 100, "off_by_more_than_1px": 0})
        self.assertEqual(m["truth_dropped"], 0)
        self.assertEqual(m["vocabulary"], ["on"])
        self.assertIn(m["tqdm"], ("stub", "package"))
        self.assertEqual(len(m["rows"]), 3 * len(te.PREDICTORS))

    def test_choice_b_records_six_zeros_and_the_date(self):
        got = self.metrics["choice_b"]
        self.assertTrue(got["all_zero"])
        self.assertRegex(got["date"], r"^\d{4}-\d{2}-\d{2}$")
        text = te.markdown_tables(self.out)
        self.assertNotIn("| fosae_names |", text)
        self.assertIn("SE: Choice b: all six official numbers are 0 "
                      "(measured %s)." % got["date"], text)

    def test_the_tables_hold_every_row(self):
        text = te.markdown_tables(self.out)
        self.assertIn("| SE | test | 1.0000 | 1.0000 | 1.0000 | 0 |", text)
        self.assertIn("| SE | test | ridge | 1.0000 |", text)
        self.assertIn("| SE | testval | frequency | +0.0000 |", text)
        self.assertIn("- SE, ridge: mAP 1.0000, above frequency 0.0000.",
                      text)


@NEED_OFFICIAL
class TestChoiceB(unittest.TestCase):

    def test_a_fosae_name_above_zero_stops_the_run(self):
        # The truth calls its predicate pred_0, so fosae_names hits it.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        spec = _toy_rung(tmp)
        for name in os.listdir(spec["truth"]):
            with open(os.path.join(spec["truth"], name), "w") as f:
                json.dump(_doc(name[:-len(".json")],
                               relations=((0, 1, "pred_0", 2, 6),)), f)
        with self.assertRaises(SystemExit) as caught:
            te.run_dataset(spec, os.path.join(tmp, "out"),
                           te.pinned_evaluator(te.OFFICIAL))
        self.assertIn("se test fosae_names mAP", str(caught.exception))
        self.assertFalse(os.path.exists(os.path.join(tmp, "out",
                                                     "metrics_se.json")))


def _val_rung(root, **kw):
    """The toy rung, but the clips differ. The train clips hold on, hold and
    on. The test clip holds on, and the val clip holds hold. The latents are
    the same in every clip, so a name map fitted on the test clip says on,
    and a name map fitted on the val clip says hold."""
    spec = _toy_rung(root, **kw)
    names = {"t1": "on", "t2": "hold", "t3": "on", "s1": "on", "v1": "hold"}
    for clip in os.listdir(spec["truth"]):
        clip = clip[:-len(".json")]
        with open(os.path.join(spec["truth"], clip + ".json"), "w") as f:
            json.dump(_doc(clip, relations=((0, 1, names[clip], 2, 6),)), f)
    return spec


class TestClipSetList(unittest.TestCase):

    def test_val_joins_test_and_testval(self):
        self.assertEqual(te.CLIPSETS, ("test", "testval", "val"))

    def test_the_members_of_each_clip_set(self):
        split = {"train": ["a"], "val": ["v"], "test": ["s"]}
        self.assertEqual(te.clipset_members(split, "test"), ["s"])
        self.assertEqual(te.clipset_members(split, "testval"), ["s", "v"])
        self.assertEqual(te.clipset_members(split, "val"), ["v"])
        with self.assertRaises(KeyError):
            te.clipset_members(split, "train")

    def test_a_split_with_no_val_clip_has_no_val_clip_set(self):
        split = {"train": ["a"], "val": [], "test": ["s"]}
        self.assertEqual(te.active_clipsets(split), ["test", "testval"])
        split["val"] = ["v"]
        self.assertEqual(te.active_clipsets(split),
                         ["test", "testval", "val"])


@NEED_BOTH
class TestValRows(unittest.TestCase):
    """The rows of the clip set val score the validation clips only."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.out = os.path.join(cls.tmp, "out")
        cls.metrics = te.run_dataset(_val_rung(cls.tmp), cls.out,
                                     te.pinned_evaluator(te.OFFICIAL),
                                     te.pinned_evaluator(te.CROSSCHECK))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def row(self, clipset, predictor):
        return te._row(self.metrics, clipset, predictor)

    def test_every_predictor_has_a_val_row(self):
        for predictor in te.PREDICTORS:
            self.assertIsNotNone(self.row("val", predictor), predictor)
        self.assertEqual(len(self.metrics["rows"]), 3 * len(te.PREDICTORS))

    def test_the_val_row_holds_the_val_clip_only(self):
        row = self.row("val", "perfect")
        self.assertEqual((row["n_clips"], row["n_instances"]), (1, 1))
        self.assertEqual(row["clip_ap"], {"v1": 1.0})
        self.assertEqual(self.row("test", "perfect")["clip_ap"], {"s1": 1.0})

    def test_the_self_check_of_val_passes(self):
        check = self.metrics["self_check"]["val"]
        self.assertTrue(check["pass"])
        self.assertEqual(check["perfect_uncut_mAP"], 1.0)

    def test_the_name_maps_of_val_are_fitted_on_the_train_clips(self):
        # The train clips say on twice and hold once, so m1_cv names the
        # predicate on. The val clip holds hold, so m1_cv misses it.
        self.assertEqual(self.metrics["probe"]["m1_cv"]["map"]["0"], "on")
        self.assertEqual(self.row("val", "m1_cv")["official"]["mAP"], 0.0)
        self.assertEqual(self.row("test", "m1_cv")["official"]["mAP"], 1.0)

    def test_m1_fit_of_val_is_fitted_on_the_val_clip_not_the_test_clip(self):
        self.assertEqual(self.row("val", "m1_fit")["official"]["mAP"], 1.0)
        self.assertEqual(self.row("test", "m1_fit")["official"]["mAP"], 1.0)

    def test_the_old_m1_fit_of_testval_keeps_its_value(self):
        # The map is fitted on the test clip and applied to both clips.
        row = self.row("testval", "m1_fit")
        self.assertEqual(row["clip_ap"], {"s1": 1.0, "v1": 0.0})
        self.assertEqual(row["official"]["mAP"], 0.5)

    def test_the_prediction_file_of_m1_fit_keeps_the_old_map(self):
        with open(os.path.join(self.out, "predictions_se_m1_fit.json")) as f:
            results = json.load(f)["results"]
        self.assertEqual(results["v1"][0]["triplet"], ["hand", "on", "cup"])

    def test_the_cross_check_agrees_on_the_val_rows(self):
        for predictor in te.PREDICTORS:
            row = self.row("val", predictor)
            self.assertEqual(row["crosscheck"], row["official"], predictor)

    def test_the_tables_hold_the_val_rows(self):
        text = te.markdown_tables(self.out)
        self.assertIn("| SE | val | 1.0000 | 1.0000 | 1.0000 | 0 |", text)
        self.assertIn("| SE | val | perfect | 1.0000 |", text)
        self.assertIn("| SE | val | frequency | +0.0000 |", text)


@NEED_BOTH
class TestValFactBlocks(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    @classmethod
    def setUpClass(cls):
        cls.evaluate = staticmethod(te.load_evaluator(te.OFFICIAL))

    def test_the_fact_blocks_get_the_clip_set_val(self):
        spec = _val_rung(self.tmp)
        path = _fact_export(self.tmp, ["s1", "v1"])
        metrics = te.run_dataset(spec, os.path.join(self.tmp, "out"),
                                 te.pinned_evaluator(te.OFFICIAL),
                                 fact_export_path=path)
        # The fact export says on in both clips. The val clip holds hold.
        fact = metrics["fact"]
        self.assertEqual(fact["test"]["official"]["mAP"], 1.0)
        self.assertEqual(fact["val"]["official"]["mAP"], 0.0)
        self.assertEqual(fact["testval"]["official"]["mAP"], 0.5)
        self.assertEqual(fact["val"]["n_clips"], 1)
        self.assertEqual(fact["val"]["n_instances"], 1)
        # The check row runs the unchanged oracle, so every set is perfect.
        for clipset in ("test", "testval", "val"):
            self.assertEqual(
                metrics["fact_check"][clipset]["official"]["mAP"], 1.0)

    def test_a_split_with_no_val_clip_gets_no_val_block(self):
        doc = _doc("a")
        split = {"train": [], "val": [], "test": ["a"]}
        truth = {"a": te.relation_instances(doc)}
        export = te.read_fact_export(_fact_export(self.tmp, ["a"]))
        block = te.fact_block({"a": doc}, truth, split, self.evaluate, export)
        self.assertEqual(sorted(block), ["test", "testval"])
        self.assertEqual(block["test"], block["testval"])


@NEED_BOTH
class TestValClipsWithNoInstance(unittest.TestCase):
    """A val clip with no true instance has no val rows, and the metrics
    file says so. `ivt_eval` does the same (see its tests)."""

    def test_val_is_skipped_in_the_rows_and_the_fact_blocks(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        spec = _toy_rung(tmp)
        with open(os.path.join(spec["truth"], "v1.json"), "w") as f:
            json.dump(_doc("v1", relations=()), f)
        path = _fact_export(tmp, ["s1", "v1"])
        m = te.run_dataset(spec, os.path.join(tmp, "out"),
                           te.pinned_evaluator(te.OFFICIAL),
                           fact_export_path=path)
        self.assertEqual(sorted(set(r["clips"] for r in m["rows"])),
                         ["test", "testval"])
        self.assertEqual(sorted(m["self_check"]), ["test", "testval"])
        self.assertEqual(m["val_skipped"], "no val clip holds a true instance")
        for key in ("fact", "fact_check"):
            self.assertEqual(sorted(m[key]), ["test", "testval"])

    def test_a_val_clip_with_an_instance_gives_no_val_skipped_key(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        m = te.run_dataset(_toy_rung(tmp), os.path.join(tmp, "out"),
                           te.pinned_evaluator(te.OFFICIAL))
        self.assertNotIn("val_skipped", m)


@NEED_BOTH
class TestRungWithNoValClip(unittest.TestCase):

    def test_the_run_has_no_val_rows_and_the_old_rows(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        spec = _toy_rung(tmp, val=())
        m = te.run_dataset(spec, os.path.join(tmp, "out"),
                           te.pinned_evaluator(te.OFFICIAL))
        self.assertEqual(sorted(set(r["clips"] for r in m["rows"])),
                         ["test", "testval"])
        self.assertEqual(sorted(m["self_check"]), ["test", "testval"])
        self.assertEqual(len(m["rows"]), 2 * len(te.PREDICTORS))
        self.assertEqual(te._row(m, "test", "perfect")["official"]["mAP"], 1.0)


def _old_metrics():
    """An older metrics file: no m1 routes, no fosae_names row."""
    official = dict((k, 0.5) for k in ("mAP", "R@50", "R@100", "P@1",
                                       "P@5", "P@10"))
    rows = [{"clips": c, "predictor": p, "n_clips": 1, "n_instances": 1,
             "official": dict(official), "crosscheck": dict(official),
             "clip_ap": {"s1": 0.5}}
            for c in ("test", "testval")
            for p in ("perfect", "frequency", "ridge")]
    check = {"perfect_uncut_mAP": 1.0, "perfect_cut_expected": 1.0,
             "clips_over_200": 0, "pass": True}
    return {"self_check": {"test": dict(check), "testval": dict(check)},
            "rows": rows, "clips": {"test": 1}}


class TestOldMetricsFiles(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        for name in ("se", "vidvrd"):
            with open(os.path.join(self.tmp, "metrics_%s.json" % name),
                      "w") as f:
                json.dump(_old_metrics(), f)

    def test_the_tables_skip_a_predictor_with_no_row(self):
        text = te.markdown_tables(self.tmp)
        self.assertIn("| SE | test | ridge | 0.5000 |", text)
        self.assertNotIn("| SE | val |", text)
        self.assertNotIn("m1_cv", text)
        self.assertNotIn("fosae_names", text)

    @unittest.skipUnless(HAVE_MATPLOTLIB, "no matplotlib")
    def test_the_figures_skip_a_predictor_with_no_row(self):
        paths = te.figures(self.tmp, os.path.join(self.tmp, "fig"))
        self.assertEqual(len(paths), 3)


class TestLadderOffsets(unittest.TestCase):

    def test_the_markers_sit_centred_within_0_4_of_their_tick(self):
        got = te._ladder_offsets(len(te.PREDICTORS))
        self.assertEqual(len(got), len(te.PREDICTORS))
        self.assertAlmostEqual(sum(got), 0.0)
        self.assertLessEqual(max(abs(x) for x in got), 0.4)
        self.assertAlmostEqual(got[0], -got[-1])


class TestRunRefusals(unittest.TestCase):

    def test_an_export_that_disagrees_with_the_split_stops_the_run(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        spec = _toy_rung(tmp)
        with open(spec["split"]) as f:
            doc = json.load(f)
        doc["video_ids"].append("t4")
        doc["split_info"]["clips"]["train"] = 4
        with open(spec["split"], "w") as f:
            json.dump(doc, f)
        with self.assertRaises(SystemExit):
            te.run_dataset(spec, os.path.join(tmp, "out"), (None, {}))

    def test_the_command_line_needs_a_dataset_to_score(self):
        with self.assertRaises(SystemExit):
            te.main(["--out", tempfile.gettempdir()])

    def test_tables_without_metrics_stop(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        with self.assertRaises(SystemExit):
            te.main(["--out", tmp, "--tables"])


# figures

def _have_matplotlib():
    try:
        import matplotlib  # noqa: F401
        return True
    except ImportError:
        return False


@NEED_BOTH
@unittest.skipUnless(_have_matplotlib(), "no matplotlib")
class TestFigures(unittest.TestCase):

    def test_the_figures_are_written_as_png(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        out = os.path.join(tmp, "out")
        spec = _toy_rung(tmp)
        te.run_dataset(spec, out, te.pinned_evaluator(te.OFFICIAL))
        paths = te.figures(out, os.path.join(tmp, "fig"))
        self.assertEqual([os.path.basename(p) for p in paths],
                         ["triplet-map-ladder.png", "triplet-clip-ap.png"])
        for path in paths:
            with open(path, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
