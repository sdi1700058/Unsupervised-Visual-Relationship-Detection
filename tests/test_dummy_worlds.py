#!/usr/bin/env python3
"""Tests for `metrics/dummy_worlds.py`, the toy worlds of the supervisors (S8).

Five kinds of test:

1. Every world passes with the real scorers.
2. Every world calls the real scorer. A test replaces the scorer by a copy
   that returns a wrong value, and the world must then fail. A world that
   copied the formula of a scorer would not notice the change.
3. The runner writes `dummy_worlds.md` and `dummy_worlds.json`. It exits
   with 1 when one world fails. A world with a missing resource is skipped
   and does not fail.
4. The comparison with a stated tolerance and with bounds.
5. The public copy of the relation worlds equals the private file.

A test that needs the official evaluator or Fast Downward skips when that
resource is absent. The tests run in a public clone that has no `data/`.

    PYTHONPATH=. .venv-local/bin/python -m unittest tests.test_dummy_worlds
"""

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from metrics import dummy_worlds as dw          # noqa: E402
from metrics import ivt_eval as ie              # noqa: E402
from metrics import relation_match as rm        # noqa: E402
from metrics import successor as sp             # noqa: E402
from metrics import triplet_eval as te          # noqa: E402
from planner import plan_check as pc            # noqa: E402
from planner import sas                         # noqa: E402
from planner.pddl.planner import find_fast_downward   # noqa: E402

HAVE_OFFICIAL = os.path.isfile(os.path.join(
    te.EVAL_SRC, te.OFFICIAL["dir"], "evaluation",
    te.OFFICIAL["module"] + ".py"))
HAVE_FD = find_fast_downward() is not None
PRIVATE_RELATION_FILE = os.path.join(ROOT, "workbench", "eval",
                                     "relation_match", "dummy_worlds.json")
NEED_OFFICIAL = unittest.skipUnless(HAVE_OFFICIAL, "no official clone")
NEED_FD = unittest.skipUnless(HAVE_FD, "Fast Downward is not built")
NEED_PRIVATE_FILE = unittest.skipUnless(
    os.path.isfile(PRIVATE_RELATION_FILE), "no private worlds file")

KEYS = {"world", "metric", "expected", "got", "pass", "why", "seed", "tol",
        "at_most", "at_least"}


def quiet_main(*args, **kwargs):
    """`dummy_worlds.main` with its progress lines kept out of the test log."""
    with contextlib.redirect_stdout(io.StringIO()):
        return dw.main(*args, **kwargs)


def by_name():
    return dict((w.__name__, w) for w in dw.WORLDS)


def corrupt(real, change):
    """A copy of the scorer `real` whose answer `change` makes wrong."""
    def broken(*args, **kwargs):
        return change(real(*args, **kwargs))
    return broken


def worse_ap(result):
    result["mAP"] = 1.0 - result["mAP"] if result["mAP"] else 0.5
    return result


def worse_components(result):
    for component in result.values():
        component["mAP"] = 0.123
    return result


def wrong_names(result):
    names, agreement = result
    return np.full(len(names), -1, dtype=int), agreement


def wrong_readout(result):
    scores, thresholds, names, agreement = result
    return scores, thresholds, np.full(len(names), -1, dtype=int), agreement


def wrong_effects(result):
    result["model"]["bit_error"]["micro"] += 0.2
    result["model"]["exact"]["micro"] -= 0.2
    return result


def wrong_plan(result):
    result["plan"] = result["plan"][:-1]
    result["reason"] = "found"
    result["found"] = True
    return result


def wrong_steps(result):
    result["mse"] = 12345.0
    result["iou"] = 0.25
    result["baseline_mse"] = 2.5
    result["ratio"] = 7.0
    return result


def wrong_violations(result):
    return dict((k, v + 1) for k, v in result.items())


def wrong_number(result):
    return 0.123


def perfect_effects(result):
    """The answer of a scorer that makes no error on a world with errors."""
    result["model"]["bit_error"]["micro"] = 0.0
    result["model"]["exact"]["micro"] = 1.0
    return result


def sentences(text):
    """The sentences of a text. A full stop ends one before a capital."""
    return [t for t in re.split(r"\.\s+(?=[A-Z])", text.strip()) if t]


def a_skipped_world():
    return dw._skipped("a_skipped_world", "none", "a resource")


class TestEveryWorldPasses(unittest.TestCase):
    """The real scorers answer as the hand arithmetic says."""

    @classmethod
    def setUpClass(cls):
        cls.results = dw.run_worlds()

    def test_each_world_passes_or_is_skipped_for_a_missing_resource(self):
        missing = {"triplet_": not HAVE_OFFICIAL, "planning_": not HAVE_FD}
        for r in self.results:
            if r["pass"] is None:
                self.assertTrue(any(missing[k] for k in missing
                                    if r["world"].startswith(k)), r["world"])
                self.assertIn("skipped, resource missing", r["why"])
            else:
                self.assertTrue(r["pass"], "%s: expected %r, got %r (%s)" % (
                    r["world"], r["expected"], r["got"], r["why"]))

    def test_a_world_with_its_resource_present_runs(self):
        by_world = dict((r["world"], r) for r in self.results)
        if HAVE_OFFICIAL:
            self.assertIs(by_world["triplet_perfect"]["pass"], True)
        if HAVE_FD:
            self.assertIs(by_world["planning_known_length"]["pass"], True)
        self.assertIs(by_world["naming_planted"]["pass"], True)

    def test_each_result_has_the_keys(self):
        for r in self.results:
            self.assertEqual(set(r), KEYS, r["world"])
            self.assertTrue(r["why"].strip(), r["world"])

    def test_the_names_are_unique_and_match_the_functions(self):
        names = [w.__name__ for w in dw.WORLDS]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual([r["world"] for r in self.results], names)

    def test_every_metric_of_the_brief_has_a_world(self):
        names = set(w.__name__ for w in dw.WORLDS)
        for prefix in ("triplet_", "pair_ap_", "naming_", "successor_",
                       "planning_", "step_check_", "plan_validity_"):
            self.assertTrue(any(n.startswith(prefix) for n in names), prefix)
        self.assertEqual(
            len([n for n in names if n.startswith("relation_match_")]), 8)
        self.assertNotIn("relation_match_file", names)

    def test_a_random_world_writes_seed_zero_and_the_others_none(self):
        seeds = dict((r["world"], r["seed"]) for r in self.results)
        self.assertEqual(seeds["successor_random"], 0)
        self.assertEqual(seeds["successor_hypercube"], 0)
        self.assertIsNone(seeds["naming_planted"])
        self.assertIsNone(seeds["triplet_perfect"])

    def test_a_random_world_gives_the_same_answer_twice(self):
        a = dw.successor_random()
        b = dw.successor_random()
        self.assertEqual(a["got"], b["got"])

    def test_the_random_world_states_its_tolerance_from_the_size(self):
        r = dw.successor_random()
        # 4 standard deviations of the mean of 180 * 12 fair coin flips.
        self.assertAlmostEqual(r["tol"], 4 * 0.5 / np.sqrt(180 * 12))
        self.assertEqual(r["expected"]["union"]["bit_error"], 0.5)

    def test_the_flip_world_is_a_negative_control(self):
        r = dw.successor_flip()
        self.assertTrue(r["pass"])
        self.assertEqual(r["seed"], 0)
        self.assertEqual(sorted(r["at_least"]), ["bit_accuracy", "bit_error"])
        self.assertEqual(r["at_most"], ["exact"])
        for rule in ("union", "safe"):
            got = r["got"][rule]
            self.assertGreater(got["bit_error"], 0.0)
            self.assertLess(got["bit_error"], 1.0)
            self.assertLess(got["exact"], 1.0)
        self.assertIn("not a STRIPS world", r["why"])
        self.assertIn("must make errors", r["why"])

    def test_the_flip_world_has_the_same_walk_as_the_hypercube_world(self):
        pairs, _ = dw._walk(6, 600, 0)
        flip = dw._flip_labels(dw._walk(6, 600, 0)[1])
        self.assertEqual(len(set(flip)), 6)
        self.assertEqual(len(pairs), len(flip))
        # each action toggles its own bit, in both directions
        for (z0, z1), label in zip(pairs, flip):
            k = int(label[len("flip"):])
            self.assertEqual(int((z0 != z1).sum()), 1)
            self.assertNotEqual(z0[k], z1[k])

    def test_the_expected_numbers_come_from_the_toy_counts(self):
        r = dw.pair_ap_equal_scores_per_clip()
        self.assertAlmostEqual(r["expected"]["own"]["ivt"], 7.0 / 12.0)
        r = dw.pair_ap_equal_scores_pooled()
        self.assertAlmostEqual(r["expected"]["own"]["ivt"], 1.0 / 3.0)

    @NEED_FD
    def test_the_planning_world_expects_the_hand_length(self):
        r = dw.planning_known_length()
        self.assertEqual(r["expected"]["length"], 3)

    def test_the_own_why_texts_have_25_words_at_most_in_a_sentence(self):
        for r in self.results:
            if r["world"].startswith("relation_match_"):
                continue    # the text comes from the worlds file
            for sentence in sentences(r["why"]):
                self.assertLessEqual(len(sentence.split()), 25,
                                     "%s: %s" % (r["world"], sentence))

    def test_the_step_check_why_texts_define_the_box_mse(self):
        for world in (dw.step_check_equal_boxes, dw.step_check_straight_line):
            why = world()["why"]
            self.assertIn("four coordinates", why)
            self.assertIn("bbox_mse", why)

    def test_the_flood_world_checks_the_exact_value_one_ninetieth(self):
        r = by_name()["relation_match_flood_every_pair"]()
        self.assertAlmostEqual(r["expected"]["coverage"], 1.0 / 90.0)
        self.assertEqual(r["at_most"], [])
        self.assertTrue(r["pass"])
        wrong = by_name()["relation_match_flood_every_pair"](
            expected={"record": 1.0, "coverage": 0.02})
        self.assertFalse(wrong["pass"])


class TestEveryWorldCallsTheRealScorer(unittest.TestCase):
    """A wrong scorer makes the world fail. A copy of its formula would not."""

    def check(self, world, module, attr, change):
        real = getattr(module, attr)
        with mock.patch.object(module, attr, corrupt(real, change)):
            r = by_name()[world]()
        self.assertIs(r["pass"], False, "%s did not notice a wrong %s.%s" % (
            world, module.__name__, attr))

    @NEED_OFFICIAL
    def test_triplet_worlds(self):
        for world in ("triplet_perfect", "triplet_no_prediction",
                      "triplet_swapped", "triplet_ranked_wrong_in_the_middle"):
            self.check(world, te, "score", worse_ap)

    def test_pair_ap_worlds(self):
        per_clip = ("own_scores", "package_scores")
        pooled = ("pooled_aps", "package_pooled_scores")
        for world, attrs in (("pair_ap_perfect_per_clip", per_clip),
                             ("pair_ap_equal_scores_per_clip", per_clip),
                             ("pair_ap_perfect_pooled", pooled),
                             ("pair_ap_equal_scores_pooled", pooled)):
            for attr in attrs:
                self.check(world, ie, attr, worse_components)

    def test_naming_worlds(self):
        for world in ("naming_planted", "naming_two_predicates_one_name"):
            self.check(world, te, "one_to_one", wrong_names)
            self.check(world, te, "jaccard_assignment", wrong_names)
            self.check(world, te, "one_to_one_assignment", wrong_names)
            self.check(world, te, "readout_scores", wrong_readout)

    def test_relation_match_worlds(self):
        names = [n for n in by_name() if n.startswith("relation_match_")]
        self.assertEqual(len(names), 8)
        for world in names:
            self.check(world, rm, "coverage_weighted_score", wrong_number)
            self.check(world, rm, "mean_matched_similarity", wrong_number)

    def test_successor_worlds(self):
        for world in ("successor_hypercube", "successor_random"):
            self.check(world, sp, "evaluate", wrong_effects)

    def test_the_flip_world_fails_when_the_scorer_makes_no_error(self):
        self.check("successor_flip", sp, "evaluate", perfect_effects)

    @NEED_FD
    def test_planning_worlds(self):
        for world in ("planning_known_length", "planning_unreachable"):
            self.check(world, sas, "run_planner", wrong_plan)

    def test_step_check_worlds(self):
        for world in ("step_check_equal_boxes", "step_check_straight_line"):
            self.check(world, pc, "step_errors", wrong_steps)

    def test_plan_validity_worlds(self):
        for world in ("plan_validity_clean", "plan_validity_teleport",
                      "plan_validity_malformed"):
            self.check(world, pc, "violations", wrong_violations)


class TestTripletSwapped(unittest.TestCase):
    """The swapped world changes the labels only, not the boxes."""

    @NEED_OFFICIAL
    def test_the_prediction_swaps_the_labels_and_keeps_the_boxes(self):
        seen = {}

        def spy(evaluate, truth, prediction, **kwargs):
            seen["truth"], seen["prediction"] = truth, prediction
            return {"mAP": 0.0}
        with mock.patch.object(te, "score", spy):
            dw.triplet_swapped()
        for clip, instances in seen["truth"].items():
            for true, pred in zip(instances, seen["prediction"][clip]):
                s, p, o = true["triplet"]
                self.assertEqual(pred["triplet"], (o, p, s))
                self.assertEqual(pred["sub_traj"], true["sub_traj"])
                self.assertEqual(pred["obj_traj"], true["obj_traj"])
                self.assertEqual(pred["duration"], true["duration"])


class TestWrongExpectation(unittest.TestCase):
    """A world with a wrong expected value fails."""

    def test_the_override_of_the_expected_value_makes_a_world_fail(self):
        self.assertTrue(dw.step_check_equal_boxes()["pass"])
        wrong = dw.step_check_equal_boxes(
            expected={"mse": 1.0, "iou": 1.0, "baseline_mse": 52.0,
                      "ratio": 0.0})
        self.assertFalse(wrong["pass"])

    def test_the_plan_validity_world_fails_with_a_wrong_count(self):
        wrong = dw.plan_validity_teleport(
            expected={"teleport": 2, "flicker": 0, "malformed": 0,
                      "offcanvas": 0})
        self.assertFalse(wrong["pass"])

    def test_a_test_copy_of_the_relation_file_with_a_wrong_value_fails(self):
        with open(dw.RELATION_WORLDS) as f:
            doc = json.load(f)
        doc["worlds"][0]["expect_coverage"] = 0.5
        tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        try:
            path = os.path.join(tmp, "copy.json")
            with open(path, "w") as f:
                json.dump(doc, f)
            worlds = dw.relation_worlds(path)
            self.assertEqual(len(worlds), 8)
            results = [w() for w in worlds]
        finally:
            shutil.rmtree(tmp)
        self.assertFalse(results[0]["pass"])
        self.assertTrue(all(r["pass"] for r in results[1:]))

    def test_a_missing_relation_file_gives_one_failing_world(self):
        worlds = dw.relation_worlds("/nonexistent/dummy_worlds.json")
        self.assertEqual(len(worlds), 1)
        self.assertEqual(worlds[0].__name__, "relation_match_file")
        r = worlds[0]()
        self.assertEqual(r["world"], worlds[0].__name__)
        self.assertFalse(r["pass"])
        self.assertIn("cannot read", r["why"])

    def test_a_bad_relation_file_gives_one_failing_world(self):
        bad = {"not json": "{ this is not json",
               "no worlds key": json.dumps({"measured_on": "x"}),
               "no name": json.dumps({"worlds": [{"estimated": []}]}),
               "not a dict": json.dumps([1, 2])}
        tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        try:
            for label, text in sorted(bad.items()):
                path = os.path.join(tmp, "bad.json")
                with open(path, "w") as f:
                    f.write(text)
                worlds = dw.relation_worlds(path)
                self.assertEqual([w.__name__ for w in worlds],
                                 ["relation_match_file"], label)
                self.assertFalse(worlds[0]()["pass"], label)
        finally:
            shutil.rmtree(tmp)

    def test_a_world_that_raises_is_a_failure_with_the_error(self):
        def boom():
            raise RuntimeError("no scorer")
        boom.__name__ = "boom"
        r = dw.run_worlds([boom])[0]
        self.assertFalse(r["pass"])
        self.assertEqual(r["world"], "boom")
        self.assertIn("no scorer", r["why"])


class TestPublicCopy(unittest.TestCase):
    """The relation worlds run in a clone that has no private folder."""

    def test_the_default_file_is_the_public_copy(self):
        self.assertEqual(
            os.path.realpath(dw.RELATION_WORLDS),
            os.path.realpath(os.path.join(ROOT, "tests", "data",
                                          "relation_match_worlds.json")))
        self.assertTrue(os.path.isfile(dw.RELATION_WORLDS))

    def test_the_public_copy_holds_the_eight_worlds(self):
        with open(dw.RELATION_WORLDS) as f:
            doc = json.load(f)
        self.assertEqual(len(doc["worlds"]), 8)
        self.assertEqual(len(dw.relation_worlds()), 8)

    @NEED_PRIVATE_FILE
    def test_the_public_copy_has_the_values_of_the_private_file(self):
        with open(dw.RELATION_WORLDS) as f:
            public = json.load(f)
        with open(PRIVATE_RELATION_FILE) as f:
            private = json.load(f)
        self.assertEqual(public, private)


class TestSkippedWorlds(unittest.TestCase):
    """A missing resource skips a world. It does not fail it."""

    def test_a_missing_official_evaluator_skips_the_triplet_worlds(self):
        with mock.patch.object(te, "EVAL_SRC", "/nonexistent/eval-src"):
            for world in (dw.triplet_perfect, dw.triplet_no_prediction,
                          dw.triplet_swapped,
                          dw.triplet_ranked_wrong_in_the_middle):
                r = world()
                self.assertIsNone(r["pass"], world.__name__)
                self.assertEqual(r["world"], world.__name__)
                self.assertEqual(set(r), KEYS)
                self.assertTrue(r["why"].startswith(
                    "skipped, resource missing"))
                self.assertIn("official evaluator", r["why"])

    def test_a_missing_fast_downward_skips_the_planning_worlds(self):
        with mock.patch.object(dw, "find_fast_downward", lambda: None):
            for world in (dw.planning_known_length, dw.planning_unreachable):
                r = world()
                self.assertIsNone(r["pass"], world.__name__)
                self.assertIn("Fast Downward", r["why"])

    def test_a_skipped_world_does_not_make_the_runner_fail(self):
        tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        try:
            code = quiet_main(["--out", tmp], worlds=[
                a_skipped_world, dw.plan_validity_teleport])
            with open(os.path.join(tmp, "dummy_worlds.json")) as f:
                doc = json.load(f)
            with open(os.path.join(tmp, "dummy_worlds.md")) as f:
                table = f.read()
        finally:
            shutil.rmtree(tmp)
        self.assertEqual(code, 0)
        self.assertEqual((doc["n_worlds"], doc["n_pass"], doc["n_fail"],
                          doc["n_skipped"]), (2, 1, 0, 1))
        self.assertFalse(doc["all_pass"])
        self.assertIn("| skipped |", table)
        self.assertIn("1 of 2 worlds pass, 1 skipped", table)

    def test_a_failure_next_to_a_skipped_world_still_exits_with_1(self):
        wrong = dw.step_check_equal_boxes(
            expected={"mse": 1.0, "iou": 1.0, "baseline_mse": 52.0,
                      "ratio": 0.0})

        def failing():
            return wrong
        failing.__name__ = "step_check_equal_boxes"
        tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        try:
            code = quiet_main(["--out", tmp], worlds=[a_skipped_world,
                                                      failing])
        finally:
            shutil.rmtree(tmp)
        self.assertEqual(code, 1)


class TestWorkFolder(unittest.TestCase):
    """A planning world never writes into /tmp."""

    def test_without_a_folder_and_without_tmpdir_the_world_stops(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("TMPDIR", None)
            with mock.patch.object(dw, "WORKDIR", None):
                with self.assertRaises(RuntimeError) as ctx:
                    dw._work_folder()
        self.assertIn("TMPDIR", str(ctx.exception))

    def test_tmpdir_gives_the_folder(self):
        tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        try:
            with mock.patch.dict(os.environ, {"TMPDIR": tmp}):
                with mock.patch.object(dw, "WORKDIR", None):
                    self.assertEqual(dw._work_folder(), tmp)
        finally:
            shutil.rmtree(tmp)

    def test_the_runner_puts_the_work_folder_under_the_out_folder(self):
        seen = []

        def spy():
            seen.append(dw._work_folder())
            return dw._result("spy", "none", 1.0, 1.0, 1e-9, "x")
        tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        try:
            quiet_main(["--out", tmp], worlds=[spy])
        finally:
            shutil.rmtree(tmp)
        self.assertEqual(seen, [tmp])
        self.assertIsNone(dw.WORKDIR)


class TestRelationShorthand(unittest.TestCase):
    """The parse rule of the worlds file."""

    def test_a_list_is_a_list_of_relations(self):
        self.assertEqual(dw.parse_relations([[0, 1], [1, 2]]),
                         [(0, 1), (1, 2)])

    def test_range_n_is_a_chain_of_n_pairs(self):
        got = dw.parse_relations("range:100")
        self.assertEqual(len(got), 100)
        self.assertEqual(got[0], (0, 1))
        self.assertEqual(got[99], (99, 100))

    def test_all_pairs_n_is_every_ordered_pair_of_two_objects(self):
        got = dw.parse_relations("all_pairs:10")
        self.assertEqual(len(got), 90)
        self.assertIn((0, 1), got)
        self.assertIn((1, 0), got)
        self.assertNotIn((3, 3), got)

    def test_another_shorthand_is_refused(self):
        with self.assertRaises(ValueError):
            dw.parse_relations("chain:5")


class TestCompare(unittest.TestCase):
    def test_a_number_inside_the_tolerance_passes(self):
        self.assertTrue(dw.compare(1.0, 1.0 + 1e-10, 1e-9))
        self.assertTrue(dw.compare(1.0, 1.0 + 5e-10, 1e-9))

    def test_a_number_outside_the_tolerance_fails(self):
        self.assertFalse(dw.compare(1.0, 1.0 + 1e-8, 1e-9))

    def test_none_equals_only_none(self):
        self.assertTrue(dw.compare(None, None, 1e-9))
        self.assertFalse(dw.compare(None, 0.0, 1e-9))
        self.assertFalse(dw.compare(0.0, None, 1e-9))

    def test_text_and_integers_must_be_equal(self):
        self.assertTrue(dw.compare("exhausted", "exhausted", 1e-9))
        self.assertFalse(dw.compare("exhausted", "found", 1e-9))
        self.assertTrue(dw.compare(3, 3, 0.0))
        self.assertFalse(dw.compare(3, 4, 0.5))

    def test_a_list_compares_item_by_item(self):
        self.assertTrue(dw.compare([1, -1, 0], [1, -1, 0], 1e-9))
        self.assertFalse(dw.compare([1, -1, 0], [1, 0, -1], 1e-9))
        self.assertFalse(dw.compare([1, 2], [1, 2, 3], 1e-9))

    def test_a_dict_needs_the_same_keys(self):
        self.assertTrue(dw.compare({"a": 1.0, "b": [0, 1]},
                                   {"a": 1.0, "b": [0, 1]}, 1e-9))
        self.assertFalse(dw.compare({"a": 1.0}, {"a": 1.0, "b": 2.0}, 1e-9))
        self.assertFalse(dw.compare({"a": 1.0}, {"b": 1.0}, 1e-9))

    def test_a_bound_key_passes_below_the_bound(self):
        self.assertTrue(dw.compare({"c": 0.02}, {"c": 0.011}, 1e-9,
                                   at_most=("c",)))
        self.assertFalse(dw.compare({"c": 0.02}, {"c": 0.03}, 1e-9,
                                    at_most=("c",)))

    def test_a_lower_bound_key_passes_above_the_bound(self):
        self.assertTrue(dw.compare({"c": 0.5}, {"c": 0.7}, 1e-9,
                                   at_least=("c",)))
        self.assertTrue(dw.compare({"c": 0.5}, {"c": 0.5}, 1e-9,
                                   at_least=("c",)))
        self.assertFalse(dw.compare({"c": 0.5}, {"c": 0.4}, 1e-9,
                                    at_least=("c",)))

    def test_a_bound_applies_at_every_depth(self):
        self.assertTrue(dw.compare({"u": {"c": 0.5, "d": 0.9}},
                                   {"u": {"c": 0.7, "d": 0.8}}, 1e-9,
                                   at_least=("c",), at_most=("d",)))
        self.assertFalse(dw.compare({"u": {"c": 0.5, "d": 0.9}},
                                    {"u": {"c": 0.7, "d": 0.95}}, 1e-9,
                                    at_least=("c",), at_most=("d",)))

    def test_a_bound_key_needs_a_number(self):
        self.assertFalse(dw.compare({"c": 0.5}, {"c": None}, 1e-9,
                                    at_least=("c",)))
        self.assertFalse(dw.compare({"c": 0.5}, {"c": float("nan")}, 1e-9,
                                    at_least=("c",)))

    def test_a_nan_never_passes(self):
        self.assertFalse(dw.compare(0.5, float("nan"), 1.0))


class TestRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_the_runner_writes_both_files(self):
        worlds = [dw.step_check_equal_boxes, dw.plan_validity_teleport]
        code = quiet_main(["--out", self.tmp], worlds=worlds)
        self.assertEqual(code, 0)
        with open(os.path.join(self.tmp, "dummy_worlds.json")) as f:
            doc = json.load(f)
        self.assertEqual([w["world"] for w in doc["worlds"]],
                         ["step_check_equal_boxes", "plan_validity_teleport"])
        self.assertEqual(set(doc["worlds"][0]), KEYS)
        self.assertTrue(doc["all_pass"])
        self.assertEqual((doc["n_worlds"], doc["n_pass"], doc["n_fail"],
                          doc["n_skipped"]), (2, 2, 0, 0))
        with open(os.path.join(self.tmp, "dummy_worlds.md")) as f:
            lines = f.read().splitlines()
        header = [i for i, line in enumerate(lines)
                  if line.startswith("| world |")]
        self.assertEqual(len(header), 1)
        self.assertEqual(lines[header[0]],
                         "| world | metric | expected | got | pass | why |")
        rows = [line for line in lines[header[0] + 2:]
                if line.startswith("|")]
        self.assertEqual(len(rows), 2)
        self.assertIn("step_check_equal_boxes", rows[0])

    def test_the_table_cell_keeps_a_bar_of_the_text_out_of_the_columns(self):
        def bar():
            return dw._result("bar", "a|b", 1.0, 1.0, 1e-9, "x | y")
        bar.__name__ = "bar"
        quiet_main(["--out", self.tmp], worlds=[bar])
        with open(os.path.join(self.tmp, "dummy_worlds.md")) as f:
            row = [line for line in f.read().splitlines()
                   if line.startswith("| bar ")][0]
        # six cells need seven bars, and the escaped bars do not count
        self.assertEqual(row.replace("\\|", "").count("|"), 7)

    def test_a_failing_world_makes_the_runner_exit_with_1(self):
        wrong = dw.step_check_equal_boxes(
            expected={"mse": 1.0, "iou": 1.0, "baseline_mse": 52.0,
                      "ratio": 0.0})

        def failing():
            return wrong
        failing.__name__ = "step_check_equal_boxes"
        code = quiet_main(["--out", self.tmp],
                          worlds=[dw.plan_validity_teleport, failing])
        self.assertEqual(code, 1)
        with open(os.path.join(self.tmp, "dummy_worlds.json")) as f:
            doc = json.load(f)
        self.assertFalse(doc["all_pass"])
        self.assertEqual(doc["n_pass"], 1)
        with open(os.path.join(self.tmp, "dummy_worlds.md")) as f:
            self.assertIn("| no |", f.read())

    def test_the_command_runs_as_a_script_and_exits_with_0(self):
        proc = subprocess.run(
            [sys.executable, os.path.join(ROOT, "metrics",
                                          "dummy_worlds.py"),
             "--out", self.tmp],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            universal_newlines=True, cwd=ROOT, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        for name in ("dummy_worlds.md", "dummy_worlds.json"):
            self.assertTrue(os.path.isfile(os.path.join(self.tmp, name)))


if __name__ == "__main__":
    unittest.main()
