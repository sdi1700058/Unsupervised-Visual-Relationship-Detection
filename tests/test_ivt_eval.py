#!/usr/bin/env python3
"""Tests for `ivt_eval.py`, ivtmetrics by the package and by an own copy.

Each expected number comes from hand arithmetic. The hand scenario has
three classes and two clips, and it gives each component (ivt, i, v, t, iv,
it) its own answer, because agreement of the package and the own copy
cannot find a wrong class table: both read the same table. A test that
needs the package skips when `ivtmetrics` or scikit-learn is absent.

    PYTHONPATH=. .venv-local/bin/python -m unittest \\
        tests.test_ivt_eval
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metrics import frame_eval as fe                             # noqa: E402
from metrics import ivt_eval as ie                              # noqa: E402
from metrics import triplet_eval as te                          # noqa: E402
from tests.test_triplet_eval import _doc, _toy_rung              # noqa: E402


def _have_ivtmetrics():
    try:
        import ivtmetrics.recognition  # noqa: F401
        return True
    except ImportError:
        return False


NEED_IVT = unittest.skipUnless(_have_ivtmetrics(), "no ivtmetrics")

# hand scenario
#
# Columns, sorted: k0 (cup, on, hand), k1 (hand, in, cup), k2 (hand, on, cup).
CLASSES = [("cup", "on", "hand"), ("hand", "in", "cup"), ("hand", "on", "cup")]
TABLE = np.array([[0, 0, 1, 1, 0, 0],
                  [1, 1, 0, 0, 1, 1],
                  [2, 1, 1, 0, 2, 1]])
CLIP_A = (np.array([[0, 0, 1], [0, 1, 0], [1, 0, 1], [0, 0, 0]]),
          np.array([[0.0, 0.1, 0.9], [0.8, 0.5, 0.2], [0.7, 0.3, 0.4],
                    [0.2, 0.6, 0.1]]))
CLIP_B = (np.array([[0, 0, 1], [0, 0, 0]]),
          np.array([[0.1, 0.9, 0.3], [0.4, 0.2, 0.5]]))
# AP of each component on clip A, by hand. 29/36 is (1 + 2/3 + 3/4) / 3.
HAND_A = {"ivt": [1 / 2., 1 / 2., 1.0], "i": [1 / 2., 29 / 36.],
          "v": [1 / 2., 5 / 6.], "t": [29 / 36., 1 / 2.],
          "iv": [1 / 2., 1 / 2., 1.0], "it": [1 / 2., 29 / 36.]}


class TestClassTable(unittest.TestCase):

    def test_class_list_sorts_the_triplets_of_every_clip(self):
        docs = {"a": _doc("a", relations=((0, 1, "on", 2, 6),)),
                "b": _doc("b", relations=((1, 0, "on", 0, 2),
                                          (0, 1, "in", 3, 4)))}
        self.assertEqual(ie.class_list(docs), CLASSES)

    def test_the_ids_are_ranks_of_the_sorted_values(self):
        self.assertEqual(ie.class_table(CLASSES).tolist(), TABLE.tolist())

    def test_a_component_with_one_class_stops_the_run(self):
        with self.assertRaises(SystemExit):
            ie.class_table([("hand", "in", "cup"), ("hand", "on", "cup")])


class TestOwnCopy(unittest.TestCase):

    def test_a_component_takes_the_largest_value_of_its_classes(self):
        got = ie.component_matrix(CLIP_A[1], TABLE, "i")
        self.assertEqual(got.tolist(), [[0.0, 0.9], [0.8, 0.5], [0.7, 0.4],
                                        [0.2, 0.6]])

    def test_each_component_of_clip_a_by_hand(self):
        got = ie.own_scores([CLIP_A], TABLE)
        for component, want in HAND_A.items():
            np.testing.assert_allclose(got[component]["AP"], want,
                                       atol=1e-12, err_msg=component)
            self.assertAlmostEqual(got[component]["mAP"], np.mean(want),
                                   places=12, msg=component)

    def test_a_class_with_no_positive_in_a_clip_is_skipped(self):
        # Clip B holds k2 only, with AP 1/2. k0 and k1 are NaN there.
        got = ie.own_scores([CLIP_A, CLIP_B], TABLE)["ivt"]
        np.testing.assert_allclose(got["AP"], [0.5, 0.5, 0.75], atol=1e-12)
        self.assertAlmostEqual(got["mAP"], 7 / 12., places=12)

    def test_an_empty_prediction_gives_the_prevalence_not_zero(self):
        # Every score ties, so the AP of a column is its share of positives.
        got = ie.own_scores([(CLIP_A[0], np.zeros((4, 3)))], TABLE)["ivt"]
        np.testing.assert_allclose(got["AP"], [0.25, 0.25, 0.5], atol=1e-12)

    def test_an_unknown_component_is_refused(self):
        with self.assertRaises(ValueError):
            ie.component_matrix(CLIP_A[0], TABLE, "vt")

    def test_a_nan_in_one_scorer_only_is_an_infinite_difference(self):
        a = ie.own_scores([CLIP_A], TABLE)
        b = ie.own_scores([CLIP_A, CLIP_B], TABLE)
        self.assertEqual(ie.largest_difference(a, a), 0.0)
        self.assertGreater(ie.largest_difference(a, b), 0.0)
        c = ie.own_scores([CLIP_B], TABLE)
        self.assertEqual(ie.largest_difference(a, c), float("inf"))


class TestPooledAP(unittest.TestCase):
    """The pooled AP joins the rows of every clip before it scores a column.
    Clip A and clip B each hold a different share of the positive class, so
    the pooled AP differs from the mean of the per-clip AP (interface C5).
    """

    def test_pooled_ap_differs_from_the_mean_of_per_clip_ap(self):
        clips = [CLIP_A, CLIP_B]
        per_clip_mean = ie.own_scores(clips, TABLE)["ivt"]["mAP"]
        pooled = ie.pooled_aps(clips, TABLE)["ivt"]
        targets_all = np.vstack([t for t, _ in clips])
        scores_all = np.vstack([s for _, s in clips])
        by_hand = [fe.average_precision(targets_all[:, k], scores_all[:, k])
                  for k in range(len(TABLE))]
        self.assertNotAlmostEqual(pooled["mAP"], per_clip_mean, places=6)
        np.testing.assert_allclose(pooled["AP"], by_hand, atol=1e-12)
        self.assertAlmostEqual(pooled["mAP"], float(np.nanmean(by_hand)),
                               places=12)

    @NEED_IVT
    def test_pooled_ap_agrees_with_compute_global_ap(self):
        clips = [CLIP_A, CLIP_B]
        own = ie.pooled_aps(clips, TABLE)
        package = ie.package_pooled_scores(clips, TABLE)
        self.assertLessEqual(ie.largest_difference(package, own),
                             ie.TOLERANCE)
        self.assertAlmostEqual(package["ivt"]["mAP"], 0.5462962962962963,
                               places=12)


@NEED_IVT
class TestPackage(unittest.TestCase):

    def test_the_package_gives_the_hand_numbers(self):
        got = ie.package_scores([CLIP_A], TABLE)
        for component, want in HAND_A.items():
            np.testing.assert_allclose(got[component]["AP"], want,
                                       atol=1e-12, err_msg=component)

    def test_the_package_gives_the_prevalence_for_an_empty_prediction(self):
        got = ie.package_scores([(CLIP_A[0], np.zeros((4, 3)))], TABLE)
        np.testing.assert_allclose(got["ivt"]["AP"], [0.25, 0.25, 0.5],
                                   atol=1e-12)

    def test_the_package_and_the_own_copy_agree_on_random_clips(self):
        rng = np.random.RandomState(1)
        clips = [((rng.rand(12, 3) < 0.4).astype(int),
                  np.round(rng.rand(12, 3), 1)) for _ in range(5)]
        diff = ie.largest_difference(ie.package_scores(clips, TABLE),
                                     ie.own_scores(clips, TABLE))
        self.assertLessEqual(diff, ie.TOLERANCE)

    def test_a_table_of_the_wrong_shape_fails_the_assertion(self):
        with self.assertRaises(AssertionError):
            ie.recognition(TABLE[:, :5])
        with self.assertRaises(AssertionError):
            ie.recognition(TABLE[::-1])

    def test_vt_never_reaches_the_package(self):
        with self.assertRaises(ValueError):
            ie.package_scores([CLIP_A], TABLE, components=("vt",))

    def test_the_numpy_error_state_comes_back(self):
        before = np.geterr()
        ie.recognition(TABLE)
        self.assertEqual(np.geterr(), before)


@NEED_IVT
class TestDecomposeOnce(unittest.TestCase):
    """`recognition` searches the class table once for each component.

    The package itself, with no change, is the reference. The ids skip
    values and are not in class order, so a copy that reads ids by rank
    or by order gives a different matrix.
    """

    def setUp(self):
        rng = np.random.RandomState(2)
        self.table = np.zeros((40, 6), dtype=int)
        self.table[:, 0] = np.arange(40)
        for j in range(1, 6):
            self.table[:, j] = rng.choice([11, 0, 9, 3, 4], size=40)
        self.clips = [((rng.rand(15, 40) < 0.3).astype(int),
                       np.round(rng.rand(15, 40), 2)) for _ in range(3)]

    def package(self):
        from ivtmetrics.recognition import Recognition
        old = np.geterr()
        m = Recognition(num_class=len(self.table))
        np.seterr(**old)
        m.bank = self.table
        return m

    def test_extract_gives_the_values_and_types_of_the_package(self):
        fast, slow = ie.recognition(self.table), self.package()
        for component in ie.COMPONENTS:
            for values in self.clips[0]:
                got = fast.extract(values, component)
                want = slow.extract(values, component)
                self.assertEqual(got.dtype, want.dtype, component)
                np.testing.assert_array_equal(got, want, component)

    def test_the_video_ap_is_the_ap_of_the_package(self):
        fast, slow = ie.recognition(self.table), self.package()
        for m in (fast, slow):
            for targets, scores in self.clips:
                m.update(targets, scores)
                m.video_end()
        for component in ie.COMPONENTS:
            got = fast.compute_video_AP(component)
            want = slow.compute_video_AP(component)
            np.testing.assert_array_equal(got["AP"], want["AP"], component)
            self.assertEqual(got["mAP"], want["mAP"], component)

    def test_the_table_is_searched_once_for_each_component(self):
        m = ie.recognition(self.table)
        with mock.patch("numpy.unique", wraps=np.unique) as unique:
            for targets, scores in self.clips:
                m.extract(targets, "iv")
                m.extract(scores, "iv")
        self.assertEqual(unique.call_count, 1)

    def test_a_new_table_after_the_search_stops_the_run(self):
        m = ie.recognition(self.table)
        m.extract(self.clips[0][0], "i")
        m.bank = self.table.copy()
        with self.assertRaises(AssertionError):
            m.extract(self.clips[0][0], "i")

    def test_the_table_of_the_package_cannot_change_in_place(self):
        m = ie.recognition(self.table)
        with self.assertRaises(ValueError):
            m.bank[1, 1] = 2
        self.table[1, 1] = 2
        self.assertNotEqual(m.bank[1, 1], 2)

    def test_the_package_object_goes_without_the_cycle_collector(self):
        # A Recognition keeps the arrays of all its clips. A reference cycle
        # keeps them until the cycle collector runs (24 GB on VidVRD).
        import gc
        import weakref
        was_on = gc.isenabled()
        gc.disable()
        try:
            m = ie.recognition(self.table)
            m.update(*self.clips[0])
            m.video_end()
            m.compute_video_AP("i")
            probe = weakref.ref(m)
            del m
            self.assertIsNone(probe())
        finally:
            if was_on:
                gc.enable()


# predictors

def _ivt_rung(root, **kw):
    """The toy rung of `test_triplet_eval.py` with two classes.

    Each clip holds (hand, on, cup) on frames [2, 6) and (cup, in, hand) on
    frames [6, 9). The export is the toy export: unit 0 binds slots (0, 1)
    with predicate 0 on at frames 2 to 5. `kw` goes to `_toy_rung`.
    """
    spec = _toy_rung(root, **kw)
    for name in os.listdir(spec["truth"]):
        clip = name[:-len(".json")]
        with open(os.path.join(spec["truth"], name), "w") as f:
            json.dump(_doc(clip, relations=((0, 1, "on", 2, 6),
                                            (1, 0, "in", 6, 9))), f)
    return spec


class TestPredictors(unittest.TestCase):

    def test_targets_mark_a_class_once(self):
        doc = _doc("a", relations=((0, 1, "on", 2, 6), (0, 1, "on", 3, 4)))
        frames = [(t, t) for t in range(10)]
        got = ie.targets(doc, frames, {("hand", "on", "cup"): 0})
        self.assertEqual(got[:, 0].tolist(), [0, 0, 1, 1, 1, 1, 0, 0, 0, 0])

    def test_frequency_needs_both_categories_at_the_frame(self):
        doc = _doc("a")
        doc["trajectories"][7] = doc["trajectories"][7][:1]
        prior = te.TripletPrior()
        prior.count(_doc("b", relations=((0, 1, "on", 0, 2),
                                         (0, 1, "on", 4, 6))))
        frames = [(t, t) for t in range(10)]
        got = ie.frequency_scores(doc, frames, [("hand", "on", "cup")], prior)
        self.assertEqual(got[:, 0].tolist(), [2.0] * 7 + [0.0] + [2.0] * 2)

    def test_frequency_needs_two_tracks_for_one_category_twice(self):
        prior = te.TripletPrior()
        prior.by_pair[("cup", "cup")]["near"] = 5
        got = ie.frequency_scores(_doc("a"), [(0, 0)],
                                  [("cup", "near", "cup")], prior)
        self.assertEqual(got.tolist(), [[0.0]])

    def test_probe_scores_take_the_largest_row_and_keep_the_floor(self):
        keys = [(0, 0, 1), (0, 1, 0), (1, 0, 1)]
        scores = np.array([[0.2, 0.7], [0.9, 0.1], [0.3, -0.4]])
        column = {("hand", "on", "cup"): 0, ("cup", "in", "hand"): 1,
                  ("hand", "in", "cup"): 2}
        got = ie.probe_scores(_doc("a"), [(0, 0), (1, 1), (2, 2)], keys,
                              scores, ["in", "on"], column, -5.0)
        self.assertEqual(got.tolist(), [[0.7, 0.9, 0.2],
                                        [-0.4, -5.0, 0.3],
                                        [-5.0, -5.0, -5.0]])


@NEED_IVT
class TestRunDataset(unittest.TestCase):
    """The toy rung with two classes, end to end."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.out = os.path.join(cls.tmp, "out")
        cls.metrics = ie.run_dataset(_ivt_rung(cls.tmp), cls.out)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def row(self, clipset, predictor):
        return [r for r in self.metrics["rows"] if r["clips"] == clipset
                and r["predictor"] == predictor][0]

    def test_perfect_gives_one_on_each_component(self):
        self.assertTrue(self.metrics["self_check"])
        for clipset in ("test", "testval"):
            for component in ie.COMPONENTS:
                self.assertEqual(self.row(clipset, "perfect")["package"]
                                 [component]["mAP"], 1.0)

    def test_frequency_ties_every_frame(self):
        # Both classes score 3 on every frame. AP = prevalence: 3/10 for
        # (cup, in, hand) and 4/10 for (hand, on, cup).
        got = self.row("test", "frequency")["package"]
        for component in ie.COMPONENTS:
            self.assertAlmostEqual(got[component]["mAP"], 0.35, places=12)

    def test_both_readouts_find_on_and_miss_in(self):
        # "on" ranks its 4 frames first: AP 1. "in" has one score on
        # every frame: AP 3/10. The mean is 0.65.
        for route in ("ridge", "m1_cv", "m1_fit", "one_to_one",
                      "jaccard_1to1"):
            got = self.row("test", route)["package"]["ivt"]
            np.testing.assert_allclose(got["AP"], [0.3, 1.0], atol=1e-12)
            self.assertAlmostEqual(got["mAP"], 0.65, places=12)

    def test_jaccard_1to1_is_a_route_and_the_old_routes_keep_their_values(
            self):
        self.assertIn("jaccard_1to1", ie.ROUTES)
        with open(os.path.join(self.out, "ivt_se.json")) as f:
            m = json.load(f)
        predictors = set(r["predictor"] for r in m["rows"])
        self.assertIn("jaccard_1to1", predictors)
        for predictor in ("ridge", "m1_cv", "m1_fit", "one_to_one"):
            row = [r for r in m["rows"]
                  if r["clips"] == "test" and r["predictor"] == predictor][0]
            self.assertAlmostEqual(row["package"]["ivt"]["mAP"], 0.65,
                                   places=12, msg=predictor)

    def test_the_routes_with_no_name_have_no_predicate_component(self):
        for predictor in ("presence", "fosae_any"):
            row = self.row("test", predictor)
            for scorer in ("package", "own"):
                for component in ("ivt", "v", "iv"):
                    self.assertIsNone(row[scorer][component]["mAP"])
                    self.assertIsNone(row[scorer][component]["AP"])
                for component in ("i", "t", "it"):
                    self.assertIsNotNone(row[scorer][component]["mAP"])
        # Both tracks are present on every frame, so every class ties.
        self.assertAlmostEqual(self.row("test", "presence")["package"]["i"]
                               ["mAP"], 0.35, places=12)
        text = ie.markdown_table(self.out)
        self.assertIn("| SE | test | presence | n/a | ", text)
        with open(os.path.join(self.out, "ivt_se.json")) as f:
            m = json.load(f)
        got = [r for r in m["rows"] if r["predictor"] == "fosae_any"][0]
        self.assertIsNone(got["package"]["v"]["mAP"])

    def test_the_package_and_the_own_copy_agree_on_each_row(self):
        self.assertTrue(self.metrics["agree"])
        self.assertEqual(len(self.metrics["rows"]), 3 * len(ie.PREDICTORS))

    def test_each_row_holds_a_pooled_value_that_agrees(self):
        for r in self.metrics["rows"]:
            self.assertIn("pooled", r)
            self.assertTrue(r["pooled"]["agree"], r["predictor"])
            self.assertLessEqual(r["pooled"]["largest_difference"],
                                 ie.TOLERANCE, r["predictor"])

    def test_the_per_clip_value_does_not_move_when_pooled_is_added(self):
        # perfect scores every class at 1.0 on both the per-clip and the
        # pooled pass: the per-clip value has not changed.
        row = self.row("test", "perfect")
        for component in ie.COMPONENTS:
            self.assertEqual(row["package"][component]["mAP"], 1.0)
            self.assertEqual(row["pooled"]["package"][component]["mAP"], 1.0)

    def test_the_metrics_file_records_the_run(self):
        with open(os.path.join(self.out, "ivt_se.json")) as f:
            m = json.load(f)
        self.assertEqual(m["package"]["ivtmetrics"], "0.1.5")
        self.assertEqual(m["classes"], [["cup", "in", "hand"],
                                        ["hand", "on", "cup"]])
        self.assertEqual(m["vocabulary"], ["in", "on"])
        self.assertEqual(m["clips"], {"train": 3, "val": 1, "test": 1})

    def test_the_table_holds_every_row(self):
        text = ie.markdown_table(self.out)
        self.assertIn("| SE | test | perfect | 1.0000 | 1.0000 |", text)
        self.assertIn("| SE | testval | ridge | 0.6500 |", text)

    def test_the_table_shows_the_pooled_it_value(self):
        text = ie.markdown_table(self.out)
        self.assertIn("it pooled", text)
        with open(os.path.join(self.out, "ivt_se.json")) as f:
            m = json.load(f)
        row = [r for r in m["rows"]
              if r["clips"] == "test" and r["predictor"] == "perfect"][0]
        pooled_it = row["pooled"]["package"]["it"]["mAP"]
        self.assertEqual(pooled_it, 1.0)
        self.assertIn("%.4f |" % pooled_it, text)


def _ivt_val_rung(root, **kw):
    """`_ivt_rung`, but the val clip holds (hand, in, cup) on frames [2, 6)
    where the other clips hold (hand, on, cup)."""
    spec = _ivt_rung(root, **kw)
    with open(os.path.join(spec["truth"], "v1.json"), "w") as f:
        json.dump(_doc("v1", relations=((0, 1, "in", 2, 6),
                                        (1, 0, "in", 6, 9))), f)
    return spec


@NEED_IVT
class TestValRows(unittest.TestCase):
    """The rows of the clip set val score the validation clips only."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.out = os.path.join(cls.tmp, "out")
        cls.metrics = ie.run_dataset(_ivt_val_rung(cls.tmp), cls.out)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def row(self, clipset, predictor):
        return [r for r in self.metrics["rows"] if r["clips"] == clipset
                and r["predictor"] == predictor][0]

    def mAP(self, clipset, predictor, component="ivt"):
        return self.row(clipset, predictor)["package"][component]["mAP"]

    def test_the_clip_sets_hold_the_clips_of_the_split(self):
        for clipset, n_clips in (("test", 1), ("testval", 2), ("val", 1)):
            row = self.row(clipset, "perfect")
            self.assertEqual((row["n_clips"], row["n_frames"]),
                             (n_clips, 10 * n_clips), clipset)

    def test_every_predictor_has_a_val_row_and_the_rows_agree(self):
        self.assertEqual(len(self.metrics["rows"]), 3 * len(ie.PREDICTORS))
        for predictor in ie.PREDICTORS:
            row = self.row("val", predictor)
            self.assertTrue(row["agree"], predictor)
            self.assertTrue(row["pooled"]["agree"], predictor)
        self.assertTrue(self.metrics["agree"])
        self.assertTrue(self.metrics["self_check"])

    def test_perfect_gives_one_on_each_component_of_val(self):
        for component in ie.COMPONENTS:
            self.assertEqual(self.mAP("val", "perfect", component), 1.0)

    def test_m1_cv_of_val_uses_the_map_of_the_train_clips(self):
        # The train clips say on, so m1_cv misses the val clip, which says
        # in. The test clip says on, so the same map finds it.
        self.assertGreater(self.mAP("test", "m1_cv"),
                           self.mAP("val", "m1_cv"))

    def test_m1_fit_of_val_is_fitted_on_the_val_clip(self):
        # The map of m1_fit on val says in, the name of the val clip. The
        # map of m1_fit on testval is fitted on the test clip and says on.
        self.assertGreater(self.mAP("val", "m1_fit"),
                           self.mAP("val", "m1_cv"))
        self.assertGreater(self.mAP("val", "m1_fit"),
                           self.mAP("testval", "m1_fit"))

    def test_the_table_holds_the_val_rows(self):
        text = ie.markdown_table(self.out)
        self.assertIn("| SE | val | perfect | 1.0000 | 1.0000 |", text)
        self.assertIn("| SE | val | ridge |", text)

    def test_the_val_rows_are_the_last_rows(self):
        self.assertEqual([r["clips"] for r in self.metrics["rows"]],
                         ["test"] * len(ie.PREDICTORS)
                         + ["testval"] * len(ie.PREDICTORS)
                         + ["val"] * len(ie.PREDICTORS))


@NEED_IVT
class TestValClipsWithNoInstance(unittest.TestCase):
    """A val clip with no true instance has no val rows, and the metrics
    file says so, as `triplet_eval` does."""

    def test_val_is_skipped_in_the_rows_and_the_fact_blocks(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        spec = _ivt_rung(tmp)
        with open(os.path.join(spec["truth"], "v1.json"), "w") as f:
            json.dump(_doc("v1", relations=()), f)
        path = _ivt_fact_export(tmp, ["s1", "v1"])
        m = ie.run_dataset(spec, os.path.join(tmp, "out"), fact_export=path)
        self.assertEqual(sorted(set(r["clips"] for r in m["rows"])),
                         ["test", "testval"])
        self.assertEqual(m["val_skipped"], "no val clip holds a true instance")
        for key in ("fact", "fact_check"):
            self.assertEqual(sorted(m[key]), ["test", "testval"])
        self.assertTrue(m["agree"])
        self.assertTrue(m["self_check"])

    def test_a_val_clip_with_an_instance_gives_no_val_skipped_key(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        m = ie.run_dataset(_ivt_rung(tmp), os.path.join(tmp, "out"))
        self.assertNotIn("val_skipped", m)


@NEED_IVT
class TestNoValClip(unittest.TestCase):

    def test_a_rung_with_no_val_clip_has_no_val_rows(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        m = ie.run_dataset(_ivt_rung(tmp, val=()), os.path.join(tmp, "out"))
        self.assertEqual(sorted(set(r["clips"] for r in m["rows"])),
                         ["test", "testval"])
        self.assertEqual(len(m["rows"]), 2 * len(ie.PREDICTORS))
        self.assertTrue(m["agree"])


@NEED_IVT
class TestRowsAreBuiltOnce(unittest.TestCase):

    def test_each_clip_gives_its_probe_rows_once(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        spec = _ivt_rung(tmp)
        with mock.patch.object(te, "probe_rows", wraps=te.probe_rows) as rows:
            ie.run_dataset(spec, os.path.join(tmp, "out"))
        # 3 train clips and 2 held clips, whatever the number of routes.
        self.assertEqual(rows.call_count, 5)


class TestReadoutRoutes(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        from metrics import frame_eval as fe
        self.rung = fe.load_rung(_toy_rung(self.tmp))

    def test_presence_scores_one_for_every_name_of_a_present_pair(self):
        got = ie.readout_rows(self.rung, ["in", "on"], "presence")
        keys, scores = got["s1"]
        self.assertEqual(len(keys), 20)
        self.assertEqual(scores.tolist(), [[1.0, 1.0]] * 20)

    def test_m1_fit_fits_on_the_test_clips_only(self):
        # The val clip holds "in" where the test clip holds "on". A fit on
        # the test and val clips ties, and the tie goes to "in".
        self.rung["docs"]["v1"] = _doc("v1", relations=((0, 1, "in", 2, 6),))
        _, scores = ie.readout_rows(self.rung, ["in", "on"], "m1_fit")["s1"]
        self.assertEqual(scores[:, 0].max(), 0.0)
        self.assertEqual(scores[:, 1].max(), 1.0)

    def test_m1_fit_of_val_fits_on_the_val_clips_only(self):
        # The same rung, with fit "val": the map says in, the name of the
        # val clip, for the rows of both clips.
        self.rung["docs"]["v1"] = _doc("v1", relations=((0, 1, "in", 2, 6),))
        got = ie.readout_rows(self.rung, ["in", "on"], "m1_fit", fit="val")
        _, scores = got["v1"]
        self.assertEqual(scores[:, 0].max(), 1.0)
        self.assertEqual(scores[:, 1].max(), 0.0)
        # The default fit is still the test clips.
        old = ie.readout_rows(self.rung, ["in", "on"], "m1_fit")["v1"][1]
        self.assertEqual(old[:, 1].max(), 1.0)


# the fact predictor (interface C2)

def _ivt_fact_export(root, clips, n_frames=10, num_objs=3,
                     vocab=("in", "on")):
    """A fact-space export matching the two relations of `_ivt_rung`:
    (hand, on, cup) at frames [2, 6), (cup, in, hand) at frames [6, 9)."""
    from planner.relation_oracle import _pair_index
    pairs = _pair_index(num_objs)
    width = len(pairs) * len(vocab)
    latents = np.zeros((n_frames, width), dtype=np.int8)
    v_on, v_in = vocab.index("on"), vocab.index("in")
    latents[2:6, pairs[(0, 1)] * len(vocab) + v_on] = 1
    latents[6:9, pairs[(1, 0)] * len(vocab) + v_in] = 1
    ids, lat = [], []
    for clip in clips:
        ids += ["%s/%06d" % (clip, t) for t in range(n_frames)]
        lat.append(latents)
    path = os.path.join(root, "fact.npz")
    np.savez(path, latents=np.vstack(lat), frame_ids=np.array(ids),
             predicates=np.array(vocab), num_objs=num_objs)
    return path


@NEED_IVT
class TestFactPairAP(unittest.TestCase):
    """`--fact-export`, the same option as `triplet_eval`: pair AP from the
    fact rows, beside the unchanged predictor rows."""

    def test_fact_and_fact_check_reach_the_perfect_ceiling(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        spec = _ivt_rung(tmp)
        path = _ivt_fact_export(tmp, ["s1", "v1"])
        out = os.path.join(tmp, "out")
        metrics = ie.run_dataset(spec, out, fact_export=path)
        for key in ("fact", "fact_check"):
            self.assertIn(key, metrics)
            for clipset in ("test", "testval", "val"):
                self.assertAlmostEqual(
                    metrics[key][clipset]["own"]["it"]["mAP"], 1.0,
                    places=12, msg=(key, clipset))
        # the old predictor rows keep their values
        self.assertEqual(self.row(metrics, "test", "perfect")
                         ["package"]["ivt"]["mAP"], 1.0)

    def test_fact_pair_scores_use_the_learned_export_frames_not_the_facts(
            self):
        # fix round 1, T2-m: a fact export that covers fewer frames than
        # the learned export must not shift the output rows. Row r of
        # the score matrix must mean frame r of the learned export, the
        # same row r that "truth" uses, whatever frames the fact export
        # itself holds.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        spec = _ivt_rung(tmp)
        rung = fe.load_rung(spec)
        docs, split = rung["docs"], rung["split"]
        held = split["test"] + split["val"]
        frames = dict(
            (c, fe.clip_frames(docs[c], rung["export"]["clips"][c]))
            for c in held)
        self.assertEqual(len(frames["s1"]), 10)

        from planner.relation_oracle import _pair_index
        pairs = _pair_index(3)
        vocab = ("in", "on")
        # only frames [2, 6), fewer than the learned export's 10 frames.
        latents = np.zeros((4, len(pairs) * len(vocab)), dtype=np.int8)
        latents[:, pairs[(0, 1)] * len(vocab) + vocab.index("on")] = 1
        ids, lat = [], []
        for clip in held:
            ids += ["%s/%06d" % (clip, t) for t in range(2, 6)]
            lat.append(latents)
        path = os.path.join(tmp, "short_fact.npz")
        np.savez(path, latents=np.vstack(lat), frame_ids=np.array(ids),
                predicates=np.array(vocab), num_objs=3)
        fact_export = te.read_fact_export(path)

        classes = ie.class_list(docs)
        column = dict((c, k) for k, c in enumerate(classes))
        scores = ie.fact_pair_scores(docs, fact_export, frames,
                                     fact_export["vocabulary"], column)
        on_col = column[("hand", "on", "cup")]
        self.assertEqual(scores["s1"].shape[0], 10)
        self.assertTrue(
            (scores["s1"][[0, 1, 6, 7, 8, 9], on_col] == 0.0).all())
        self.assertTrue((scores["s1"][2:6, on_col] > 0.0).all())

    @staticmethod
    def row(metrics, clipset, predictor):
        return [r for r in metrics["rows"] if r["clips"] == clipset
                and r["predictor"] == predictor][0]


class TestCommandLine(unittest.TestCase):

    def test_the_command_line_needs_a_dataset(self):
        with self.assertRaises(SystemExit):
            ie.main(["--out", tempfile.gettempdir()])

    def test_tables_without_metrics_stop(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        with self.assertRaises(SystemExit):
            ie.main(["--out", tmp, "--tables"])
