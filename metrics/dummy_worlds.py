#!/usr/bin/env python3
"""Dummy worlds: each metric on a small world with a known answer (S8).

The supervisors ask for a check of every metric on small toy worlds. The
check comes before anyone trusts the metric on real data
(`notes/thesis/SUPERVISOR.md`, section 4, and THESIS-MODEL.md section H.4).
A world builds its input in memory and calls the real scorer of the project.
No world copies the formula of a scorer.

A world returns a result with the keys `world`, `metric`, `expected`, `got`,
`pass` and `why`. It also returns `seed`, `tol`, `at_most` and `at_least`.
The `seed` is 0 for a random world, else None. The `tol` is the stated
tolerance. The keys in `at_most` and `at_least` are upper and lower bounds in
`expected`. The values `expected` and `got` are a number, a text, a list or a
dict of these. Each world takes an optional `expected` that replaces its
default value. A test uses it to make a world fail.

A world whose resource is missing returns `pass` None and a `why` that starts
with "skipped, resource missing". The two resources are the official triplet
evaluator and Fast Downward. The runner counts a skipped world apart and does
not count it as a failure.

    .venv-local/bin/python metrics/dummy_worlds.py --out <folder>

The command writes `dummy_worlds.md` (one table) and `dummy_worlds.json`. It
exits with 1 when one world fails or stops. A planning world writes its
files in a temporary folder inside `<folder>`, never in `/tmp`.

The worlds of relation matching come from a JSON file (`RELATION_WORLDS`).
The file is a public copy of `workbench/eval/relation_match/dummy_worlds.json`.
A test checks that the two files hold the same values. The runner reads each
world of the file with this parse rule:

- A list of lists is a list of relations. Each inner list holds the objects
  of one relation.
- "range:N" is the chain of N pairs (0, 1), (1, 2) up to (N-1, N).
- "all_pairs:N" is every ordered pair (a, b) of N objects with a different
  from b. It holds N * (N - 1) relations.
- The fields `expect_record` and `expect_coverage` hold the expected values
  of `mean_matched_similarity` and `coverage_weighted_score`. The field
  `expect_coverage_ordered` holds the second value with `ordered=True`. The
  field `expect_coverage_is_upper_bound` makes `expect_coverage` an upper
  bound. `EXACT_VALUES` replaces such a bound by the hand value.

numpy, scipy and the standard library, Python 3.6. The triplet worlds need
the pinned official evaluator in `data/deps/eval-src/`. The planning worlds
need Fast Downward.
"""

import argparse
import functools
import json
import math
import numbers
import os
import re
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from metrics import frame_eval as fe             # noqa: E402
from metrics import ivt_eval as ie               # noqa: E402
from metrics import relation_match as rm         # noqa: E402
from metrics import successor as sp              # noqa: E402
from metrics import triplet_eval as te           # noqa: E402
from planner import plan_check as pc             # noqa: E402
from planner import plan_validity as pv          # noqa: E402
from planner import sas                          # noqa: E402
from planner.pddl.planner import find_fast_downward, replay   # noqa: E402

SEED = 0
TOL = 1e-9
RELATION_WORLDS = os.path.join(ROOT, "tests", "data",
                               "relation_match_worlds.json")
# The folder of the planning worlds. The runner sets it to its output folder.
WORKDIR = None
OUT_MD = "dummy_worlds.md"
OUT_JSON = "dummy_worlds.json"


# the result of a world, and its comparison

def compare(expected, got, tol, at_most=(), at_least=()):
    """True when `got` matches `expected`.

    Numbers match when they differ by `tol` at most. A NaN never matches.
    Texts, booleans and None must be equal. Lists match item by item. Dicts
    need the same keys. A key of `at_most` matches when `got` is not above
    `expected` plus `tol`. A key of `at_least` matches when `got` is not
    below `expected` minus `tol`. A bound key matches at every depth of a
    dict and needs a number.
    """
    if isinstance(expected, dict):
        if not isinstance(got, dict) or set(expected) != set(got):
            return False
        for key in expected:
            if key in at_most:
                ok = _number(got[key]) and got[key] <= expected[key] + tol
            elif key in at_least:
                ok = _number(got[key]) and got[key] >= expected[key] - tol
            else:
                ok = compare(expected[key], got[key], tol, at_most, at_least)
            if not ok:
                return False
        return True
    if isinstance(expected, (list, tuple)):
        return (isinstance(got, (list, tuple)) and len(expected) == len(got)
                and all(compare(e, g, tol, at_most, at_least)
                        for e, g in zip(expected, got)))
    if expected is None or got is None:
        return expected is None and got is None
    if isinstance(expected, (bool, np.bool_)) or isinstance(got, (bool,
                                                                  np.bool_)):
        return (isinstance(expected, (bool, np.bool_))
                and isinstance(got, (bool, np.bool_))
                and bool(expected) == bool(got))
    if _number(expected) and _number(got):
        if math.isnan(float(expected)) or math.isnan(float(got)):
            return False
        return abs(float(got) - float(expected)) <= tol
    return expected == got


def _number(value):
    return (isinstance(value, numbers.Real)
            and not isinstance(value, (bool, np.bool_)))


def _result(world, metric, expected, got, tol, why, seed=None, at_most=(),
            at_least=()):
    """The result of one world. The verdict comes from `compare`."""
    expected = fe.jsonable(expected)
    got = fe.jsonable(got)
    return {"world": world, "metric": metric, "expected": expected,
            "got": got,
            "pass": bool(compare(expected, got, tol, tuple(at_most),
                                 tuple(at_least))),
            "why": why, "seed": seed, "tol": tol, "at_most": list(at_most),
            "at_least": list(at_least)}


def _skipped(world, metric, resource):
    """The result of a world that cannot run because `resource` is missing.
    `pass` is None. The runner counts such a world as skipped, not as
    failed."""
    return {"world": world, "metric": metric, "expected": None, "got": None,
            "pass": None,
            "why": "skipped, resource missing: %s." % resource, "seed": None,
            "tol": None, "at_most": [], "at_least": []}


def _needs(missing, metric):
    """A decorator for a world that needs a resource. `missing()` returns
    None when the resource is present, else the name of the resource."""
    def decorate(world):
        @functools.wraps(world)
        def guarded(expected=None):
            absent = missing()
            if absent:
                return _skipped(world.__name__, metric, absent)
            return world(expected)
        return guarded
    return decorate


def _missing_official():
    path = os.path.join(te.EVAL_SRC, te.OFFICIAL["dir"], "evaluation",
                        te.OFFICIAL["module"] + ".py")
    if os.path.isfile(path):
        return None
    return "the official evaluator (%s, commit %s) in %s" % (
        te.OFFICIAL["repo"], te.OFFICIAL["commit"][:7], te.EVAL_SRC)


def _missing_fast_downward():
    if find_fast_downward() is not None:
        return None
    return "Fast Downward (see planner/install_fd.sh)"


def _pick(expected, default):
    return default if expected is None else expected


# 1. triplet mAP

def _official():
    """The `evaluate` function of the pinned official evaluator. The first
    call loads it and the later calls reuse it."""
    if "evaluate" not in _official.__dict__:
        _official.evaluate = te.pinned_evaluator(te.OFFICIAL)[0]
    return _official.evaluate


HAND = (0, 0, 19, 19)
CUP = (30, 30, 39, 39)
BALL = (60, 60, 79, 79)
FOOT = (100, 100, 119, 119)


def _instance(triplet, duration, sub, obj, score=None):
    """One relation instance with the boxes held constant."""
    n = duration[1] - duration[0]
    out = {"triplet": tuple(triplet), "duration": tuple(duration),
           "sub_traj": [tuple(sub)] * n, "obj_traj": [tuple(obj)] * n}
    if score is not None:
        out["score"] = score
    return out


def _toy_truth():
    """Two clips. c1 holds two relations and c2 holds one."""
    return {"c1": [_instance(("hand", "hold", "cup"), (0, 8), HAND, CUP),
                   _instance(("hand", "touch", "ball"), (4, 12), HAND, BALL)],
            "c2": [_instance(("foot", "kick", "ball"), (2, 6), FOOT, BALL)]}


def _triplet_map(truth, prediction):
    return te.score(_official(), truth, prediction, top_returns=200)["mAP"]


TRIPLET_TOL = 1e-4   # the official evaluator rounds the mAP to 4 decimals
TRIPLET_METRIC = "triplet mAP (official evaluator)"
needs_official = _needs(_missing_official, TRIPLET_METRIC)


@needs_official
def triplet_perfect(expected=None):
    truth = _toy_truth()
    prediction = dict((c, te.perfect_predictions(g))
                      for c, g in truth.items())
    return _result(
        "triplet_perfect", TRIPLET_METRIC,
        _pick(expected, 1.0), _triplet_map(truth, prediction), TRIPLET_TOL,
        "The prediction is the truth with score 1.0. Every instance matches "
        "and every AP is 1.0.")


@needs_official
def triplet_no_prediction(expected=None):
    truth = _toy_truth()
    prediction = dict((c, []) for c in truth)
    return _result(
        "triplet_no_prediction", TRIPLET_METRIC,
        _pick(expected, 0.0), _triplet_map(truth, prediction), TRIPLET_TOL,
        "The model predicts nothing. No instance matches, so the mAP is 0.")


@needs_official
def triplet_swapped(expected=None):
    truth = _toy_truth()
    prediction = {}
    for clip, instances in truth.items():
        # Only the labels swap. The boxes and the spans stay as they are.
        prediction[clip] = [
            dict(i, triplet=(i["triplet"][2], i["triplet"][1],
                             i["triplet"][0]), score=1.0)
            for i in instances]
    return _result(
        "triplet_swapped", TRIPLET_METRIC,
        _pick(expected, 0.0), _triplet_map(truth, prediction), TRIPLET_TOL,
        "Each prediction swaps the subject label and the object label. It "
        "keeps the boxes and the span. The triplet strings differ from the "
        "truth, so no instance matches.")


@needs_official
def triplet_ranked_wrong_in_the_middle(expected=None):
    truth = _toy_truth()
    c1 = truth["c1"]
    wrong = _instance(("hand", "hold", "ball"), (0, 8), HAND, BALL, 0.9)
    first = dict(c1[0], score=1.0)
    last = dict(c1[1], score=0.8)
    prediction = {"c1": [first, wrong, last],
                  "c2": te.perfect_predictions(truth["c2"])}
    return _result(
        "triplet_ranked_wrong_in_the_middle",
        TRIPLET_METRIC,
        _pick(expected, 11.0 / 12.0), _triplet_map(truth, prediction),
        TRIPLET_TOL,
        "In c1 the ranking is right, wrong, right. Precision is 1 at recall "
        "1/2. It is 2/3 at recall 1. So the VOC all-point AP is 1/2 + 1/2 * "
        "2/3 = 5/6. Clip c2 is perfect with AP 1. The mean is 11/12.")


# 2. pair AP

PAIR_CLASSES = [("foot", "kick", "ball"), ("hand", "hold", "cup"),
                ("hand", "touch", "ball")]
PAIR_COMPONENTS = ("ivt", "i", "t")


def _pair_clips():
    """`(targets, truth)` of two clips of frames (rows) by the 3 classes.

    Clip A has 4 frames: class 0 on frames 0 and 1, class 1 on frame 2.
    Clip B has 2 frames: class 0 on frame 0, class 2 on frames 0 and 1.
    """
    a = np.zeros((4, 3), dtype=int)
    a[0:2, 0] = 1
    a[2, 1] = 1
    b = np.zeros((2, 3), dtype=int)
    b[0, 0] = 1
    b[:, 2] = 1
    return a, b


def _have_package():
    try:
        import ivtmetrics   # noqa: F401
        import sklearn      # noqa: F401
    except ImportError:
        return False
    return True


def _pair_got(clips, table, pooled):
    """The mAP of the three components by the own copy and by the package."""
    own = (ie.pooled_aps if pooled else ie.own_scores)(clips, table)
    got = {"own": dict((c, own[c]["mAP"]) for c in PAIR_COMPONENTS)}
    if _have_package():
        package = (ie.package_pooled_scores if pooled
                   else ie.package_scores)(clips, table, PAIR_COMPONENTS)
        got["package"] = dict((c, package[c]["mAP"])
                              for c in PAIR_COMPONENTS)
    return got


def _pair_world(world, expected, scores_of, pooled, why):
    table = ie.class_table(PAIR_CLASSES)
    clips = [(t, scores_of(t)) for t in _pair_clips()]
    got = _pair_got(clips, table, pooled)
    if "package" not in got:
        expected = dict((k, v) for k, v in expected.items() if k == "own")
        why += " The ivtmetrics package is absent, so only the own copy ran."
    return _result(world, "pair AP (ivt_eval, %s)" % (
        "pooled" if pooled else "mean of the clips"), expected, got, TOL, why)


def _both(values):
    return {"own": dict(values), "package": dict(values)}


def pair_ap_perfect_per_clip(expected=None):
    ones = dict((c, 1.0) for c in PAIR_COMPONENTS)
    return _pair_world(
        "pair_ap_perfect_per_clip", _pick(expected, _both(ones)),
        lambda t: t.astype(np.float64), False,
        "The scores equal the targets. Every column that has a positive "
        "has AP 1.0, in each clip and in the mean.")


def pair_ap_perfect_pooled(expected=None):
    ones = dict((c, 1.0) for c in PAIR_COMPONENTS)
    return _pair_world(
        "pair_ap_perfect_pooled", _pick(expected, _both(ones)),
        lambda t: t.astype(np.float64), True,
        "The scores equal the targets. The pooled AP of each column is 1.0.")


def pair_ap_equal_scores_per_clip(expected=None):
    values = {"ivt": 7.0 / 12.0, "i": 9.0 / 16.0, "t": 0.5}
    return _pair_world(
        "pair_ap_equal_scores_per_clip", _pick(expected, _both(values)),
        lambda t: np.ones(t.shape), False,
        "All scores are equal, so the AP of a column is its share of positive "
        "frames. Class 0 has 2/4 in clip A and 1/2 in clip B. Class 1 has "
        "1/4 in A and no positive in B. Class 2 has none in A and 2/2 in B. "
        "A clip without a positive does not count. The class means are 1/2, "
        "1/4 and 1, so the ivt mAP is 7/12. The subject component gives "
        "(1/2 + 5/8) / 2 = 9/16 and the object component gives 1/2.")


def pair_ap_equal_scores_pooled(expected=None):
    values = {"ivt": 1.0 / 3.0, "i": 0.5, "t": 5.0 / 12.0}
    return _pair_world(
        "pair_ap_equal_scores_pooled", _pick(expected, _both(values)),
        lambda t: np.ones(t.shape), True,
        "All scores are equal and the 6 frames form one pass. The shares of "
        "positive frames are 3/6, 1/6 and 2/6 for the classes, so the ivt mAP "
        "is 1/3. The subject component gives (3/6 + 3/6) / 2 = 1/2 and the "
        "object component gives (4/6 + 1/6) / 2 = 5/12.")


# 3. naming

NAMING_ROUTES = ("m1_cv", "one_to_one", "jaccard_1to1")


def _planted(rows, names, counts_of):
    """`(counts, labels)`. Row r has name names[r]. `counts_of` maps a
    predicate to its rows and count."""
    labels = np.zeros((rows, int(max(names)) + 1), dtype=int)
    labels[np.arange(rows), names] = 1
    counts = np.zeros((rows, len(counts_of)), dtype=int)
    for p, (on_rows, count) in enumerate(counts_of):
        counts[list(on_rows), p] = count
    return counts, labels


def _naming_got(counts, labels):
    got = {}
    for route in NAMING_ROUTES:
        _, _, names, agreement = te.readout_scores(
            route, (counts, labels), (counts, labels), len(counts))
        got[route] = {"names": names.tolist(),
                      "agreement": agreement.tolist()}
    return got


def naming_planted(expected=None):
    # Predicate 0 holds name 2 on rows 6 to 8 and fires once on row 3.
    counts, labels = _planted(
        9, [0, 0, 0, 1, 1, 1, 2, 2, 2],
        [((6, 7, 8, 3), 2), ((0, 1, 2), 1), ((3, 4, 5), 3)])
    planted = {"names": [2, 0, 1], "agreement": [0.75, 1.0, 1.0]}
    default = dict((route, planted) for route in NAMING_ROUTES)
    return _result(
        "naming_planted", "naming routes (m1_cv, one_to_one, jaccard_1to1)",
        _pick(expected, default), _naming_got(counts, labels), TOL,
        "The planted names are 2, 0 and 1 for the three predicates. "
        "Predicate 0 fires once on a row of another name. Its agreement is "
        "3/4 for every route. The other two predicates are exact.")


def naming_two_predicates_one_name(expected=None):
    # Predicates 0 and 1 both fire on name 0. Predicate 1 fires on half of it.
    counts, labels = _planted(
        8, [0, 0, 0, 0, 1, 1, 1, 1],
        [((0, 1, 2, 3), 2), ((0, 1), 1), ((4, 5, 6, 7), 3)])
    default = {
        "m1_cv": {"names": [0, 0, 1], "agreement": [1.0, 1.0, 1.0]},
        "one_to_one": {"names": [0, -1, 1], "agreement": [1.0, 0.0, 1.0]},
        "jaccard_1to1": {"names": [0, -1, 1], "agreement": [1.0, 0.0, 1.0]}}
    return _result(
        "naming_two_predicates_one_name",
        "naming routes (m1_cv, one_to_one, jaccard_1to1)",
        _pick(expected, default), _naming_got(counts, labels), TOL,
        "Two predicates fire on name 0. The many-to-one map m1_cv gives the "
        "name to both. The one-to-one routes give it to predicate 0 only, "
        "which covers all the rows of the name. Predicate 1 gets -1 and "
        "agreement 0.")


# 4. relation matching

def parse_relations(spec):
    """The relations of a worlds file field, as a list of tuples. See the
    parse rule in the docstring of this module."""
    if isinstance(spec, str):
        kind, _, number = spec.partition(":")
        if kind == "range" and number.isdigit():
            return [(i, i + 1) for i in range(int(number))]
        if kind == "all_pairs" and number.isdigit():
            n = int(number)
            return [(a, b) for a in range(n) for b in range(n) if a != b]
        raise ValueError("unknown shorthand %r" % (spec,))
    return [tuple(rel) for rel in spec]


# The file bounds the coverage of the flood world by 0.02. The truth holds one
# pair, and the estimate holds 10 * 9 = 90 ordered pairs. Only one estimated
# pair can match the true pair, so the hand value is 1/90.
EXACT_VALUES = {"flood_every_pair": {"coverage": 1.0 / 90.0}}


def _relation_world(spec):
    exact = EXACT_VALUES.get(spec["name"], {})

    def world(expected=None):
        estimated = parse_relations(spec["estimated"])
        truth = parse_relations(spec["truth"])
        default = {"record": spec["expect_record"],
                   "coverage": spec["expect_coverage"]}
        got = {"record": rm.mean_matched_similarity(estimated, truth),
               "coverage": rm.coverage_weighted_score(estimated, truth)}
        if "expect_coverage_ordered" in spec:
            default["coverage_ordered"] = spec["expect_coverage_ordered"]
            got["coverage_ordered"] = rm.coverage_weighted_score(
                estimated, truth, ordered=True)
        default.update(exact)
        at_most = (("coverage",) if spec.get("expect_coverage_is_upper_bound")
                   and "coverage" not in exact else ())
        why = spec["why"]
        if exact:
            why += (" The file bounds the coverage by %g. The exact value is "
                    "1/90, because only one of the 90 ordered pairs can "
                    "match the true pair." % spec["expect_coverage"])
        if spec.get("record_is_wrong"):
            why += (" The record metric disagrees with the reader on this"
                    " world.")
        return _result(
            world.__name__, "relation matching (record, coverage)",
            _pick(expected, default), got, TOL, why, at_most=at_most)
    world.__name__ = "relation_match_" + spec["name"]
    return world


def relation_worlds(path=RELATION_WORLDS):
    """The worlds of the file at `path`, one for each entry. A file that
    the runner cannot read gives one world that fails and says why. The
    world has the name `relation_match_file`."""
    try:
        with open(path) as f:
            doc = json.load(f)
        worlds = [_relation_world(spec) for spec in doc["worlds"]]
        if not worlds:
            raise ValueError("the file holds no world")
    except (IOError, OSError, ValueError, KeyError, TypeError) as error:
        reason = "%s: %s" % (type(error).__name__, error)

        def unreadable(expected=None):
            return _result(
                "relation_match_file", "relation matching", True, False, TOL,
                "The runner cannot read the worlds file %s. %s." % (
                    path, reason))
        unreadable.__name__ = "relation_match_file"
        return [unreadable]
    return worlds


# 5. successor prediction

def _transition_rows(pairs, labels, n_train_share=0.7):
    """`(latents, frame_ids, labels, split)` of transitions, each one a clip
    of two rows. The first 70 percent of the clips are train."""
    z, f, lab, split = [], [], [], []
    cut = int(n_train_share * len(pairs))
    for k, ((z0, z1), label) in enumerate(zip(pairs, labels)):
        for t, state in enumerate((z0, z1)):
            z.append(np.asarray(state, dtype=np.int8))
            f.append("w%05d/%06d" % (k, t))
            lab.append(label)
            split.append("train" if k < cut else "test")
    return np.array(z), f, np.array(lab, dtype=str), np.array(split)


def _walk(n_bits, n_steps, seed):
    """A random walk on the hypercube of `n_bits`. Action up_k adds bit k
    and needs bit k at 0. Action down_k deletes it and needs bit k at 1.
    Each action changes one fixed bit by a constant effect, as STRIPS does."""
    rng = np.random.RandomState(seed)
    state = rng.rand(n_bits) < 0.5
    pairs, labels = [], []
    for _ in range(n_steps):
        k = rng.randint(n_bits)
        labels.append(("down%d" if state[k] else "up%d") % k)
        nxt = state.copy()
        nxt[k] = ~state[k]
        pairs.append((state.astype(np.int8), nxt.astype(np.int8)))
        state = nxt
    return pairs, labels


def _successor_numbers(rows, unit="segment"):
    """`{rule: {bit_error, exact, unknown}}` of the model on the test rows.
    `unknown` counts the test transitions whose action has no train
    transition. The scores leave them out."""
    out = {}
    for rule in sp.RULES:
        r = sp.evaluate(rows[0], rows[1], rows[2], rows[3], unit, rule)
        out[rule] = {"bit_error": r["model"]["bit_error"]["micro"],
                     "exact": r["model"]["exact"]["micro"],
                     "unknown": r["counts"]["test_without_train"]}
    return out


def successor_hypercube(expected=None):
    pairs, labels = _walk(n_bits=6, n_steps=600, seed=SEED)
    got = _successor_numbers(_transition_rows(pairs, labels))
    default = dict((rule, {"bit_error": 0.0, "exact": 1.0, "unknown": 0})
                   for rule in sp.RULES)
    return _result(
        "successor_hypercube", "successor prediction (union and safe rule)",
        _pick(expected, default), got, TOL,
        "A walk of 600 steps on the hypercube of 6 bits, seed 0. Each of the "
        "12 actions adds or deletes one fixed bit. The effects are constant, "
        "so both rules predict every test successor. The bit error is 0 and "
        "the exact share is 1.",
        seed=SEED)


def _flip_labels(labels):
    """One action for each bit, whatever the direction: `flip_k` replaces
    `up_k` and `down_k`. Action `flip_k` toggles bit k."""
    return [re.sub(r"^(up|down)", "flip", label) for label in labels]


def successor_flip(expected=None):
    n_bits = 6
    pairs, labels = _walk(n_bits=n_bits, n_steps=600, seed=SEED)
    rows = _transition_rows(pairs, _flip_labels(labels))
    measured = _successor_numbers(rows)
    n_test = int((rows[3] == "test").sum() // 2)
    one_bit = 1.0 / (n_test * n_bits)    # one wrong bit in the whole test
    one_state = 1.0 / n_test             # one wrong transition in the test
    default = dict((rule, {"bit_error": one_bit, "bit_accuracy": one_bit,
                           "exact": 1.0 - one_state, "unknown": 0})
                   for rule in sp.RULES)
    got = dict((rule, {"bit_error": m["bit_error"],
                       "bit_accuracy": 1.0 - m["bit_error"],
                       "exact": m["exact"], "unknown": m["unknown"]})
               for rule, m in measured.items())
    return _result(
        "successor_flip", "successor prediction (union and safe rule)",
        _pick(expected, default), got, TOL,
        "This is a negative control. The walk is the walk of the hypercube "
        "world, seed 0, with one action for each bit. Action k toggles "
        "bit k in both directions. The effect depends on the state, so the "
        "world is not a STRIPS world, and a constant effect cannot fit it. "
        "Both rules must make errors. The bit error lies above 0 and below "
        "1, and the exact share lies below 1. By hand, the safe rule keeps "
        "the state and misses the toggled bit, so its bit error is 1/6. The "
        "union rule sets the bit to 1, so it errs when the bit was 1, which "
        "is about 1/12 of the bits.",
        seed=SEED, at_most=("exact",), at_least=("bit_error", "bit_accuracy"))


def successor_random(expected=None):
    n_bits, n_steps, n_actions = 12, 600, 6
    rng = np.random.RandomState(SEED)
    pairs = [(rng.rand(n_bits) < 0.5, rng.rand(n_bits) < 0.5)
             for _ in range(n_steps)]
    labels = ["a%d" % rng.randint(n_actions) for _ in range(n_steps)]
    rows = _transition_rows(pairs, labels)
    got = _successor_numbers(rows)
    n_test = int((rows[3] == "test").sum() // 2)
    # The prediction does not depend on the test successor, so each test bit
    # is a fair coin flip against it. The mean of n flips has a standard
    # deviation of 0.5 / sqrt(n). The tolerance is 4 of them.
    tol = 4 * 0.5 / math.sqrt(n_test * n_bits)
    default = dict((rule, {"bit_error": 0.5, "unknown": 0})
                   for rule in sp.RULES)
    got = dict((rule, {"bit_error": got[rule]["bit_error"],
                       "unknown": got[rule]["unknown"]}) for rule in sp.RULES)
    return _result(
        "successor_random", "successor prediction (union and safe rule)",
        _pick(expected, default), got, tol,
        "The successor states are random bits, seed 0, with no link to the "
        "pre-state. The test has %d transitions of %d bits. Each bit is a "
        "fair coin flip against the prediction, so the bit error is 0.5. "
        "The tolerance is 4 standard deviations, 4 * 0.5 / sqrt(%d * %d)."
        % (n_test, n_bits, n_test, n_bits), seed=SEED)


# 6. planning

CHAIN = [{"pre": {0: 0}, "add": [0], "del": []},
         {"pre": {0: 1, 1: 0}, "add": [1], "del": []},
         {"pre": {1: 1, 2: 0}, "add": [2], "del": []},
         {"pre": {2: 1, 3: 0}, "add": [3], "del": []}]
SHORTCUT = {"pre": {1: 1, 2: 0, 3: 0}, "add": [2, 3], "del": []}


PLANNING_METRIC = "planning (Fast Downward, blind A*)"
needs_fast_downward = _needs(_missing_fast_downward, PLANNING_METRIC)


def _work_folder():
    """The folder for the temporary files of a world. It is `WORKDIR`, which
    the runner sets, or else `$TMPDIR`. A world never writes into `/tmp`."""
    if WORKDIR:
        return WORKDIR
    folder = os.environ.get("TMPDIR")
    if not folder or not os.path.isdir(folder):
        raise RuntimeError("TMPDIR names no folder. Set TMPDIR so that no "
                           "world writes into /tmp.")
    return folder


def _plan(operators, init, goal):
    """The result of the blind planner of `planner/sas.py` on a SAS file."""
    folder = tempfile.mkdtemp(dir=_work_folder())
    try:
        path = os.path.join(folder, "task.sas")
        sas.write_sas(path, len(init), operators, np.array(init, np.int8),
                      np.array(goal, np.int8))
        return sas.run_planner(path, "blind", folder, time_limit="60s",
                               memory_limit="2G")
    finally:
        shutil.rmtree(folder)


@needs_fast_downward
def planning_known_length(expected=None):
    init, goal = [0, 0, 0, 0], [1, 1, 1, 1]
    operators = CHAIN + [SHORTCUT]
    r = _plan(operators, init, goal)
    reaches = bool(r["plan"]) and bool(np.array_equal(
        replay(init, operators, r["plan"])[-1], goal))
    got = {"found": r["found"], "reason": r["reason"],
           "length": len(r["plan"]), "reaches_goal": reaches}
    default = {"found": True, "reason": "found", "length": 3,
               "reaches_goal": True}
    return _result(
        "planning_known_length", PLANNING_METRIC,
        _pick(expected, default), got, TOL,
        "4 bits, start 0000 and goal 1111. Four chain operators set one bit "
        "each. One shortcut sets bits 2 and 3 together. Bits 0 and 1 need "
        "two steps and the shortcut needs one, so the shortest plan has 3 "
        "steps. Blind A* returns a shortest plan.")


@needs_fast_downward
def planning_unreachable(expected=None):
    r = _plan(CHAIN[:3], [0, 0, 0, 0], [1, 1, 1, 1])
    got = {"found": r["found"], "reason": r["reason"],
           "returncode": r["returncode"], "length": len(r["plan"])}
    default = {"found": False, "reason": "exhausted", "returncode": 12,
               "length": 0}
    return _result(
        "planning_unreachable", PLANNING_METRIC,
        _pick(expected, default), got, TOL,
        "No operator sets bit 3, so the goal 1111 is unreachable. A* expands "
        "every reachable state and stops with exit code 12, the reason "
        "exhausted.")


# 7. the step check

# The linear baseline of `planner/windows.py` runs in float32. It gives
# 52.000003 where the hand value is 52, so the tolerance is 1e-4.
STEP_TOL = 1e-4

def _box(x):
    return [float(x), 10.0, float(x) + 10.0, 20.0]


def _boxes(xs):
    return np.array([[_box(x)] for x in xs])


def step_check_equal_boxes(expected=None):
    real = _boxes([0, 1, 4, 9, 16, 25])
    r = pc.step_errors(real, real)
    got = {"mse": r["mse"], "iou": r["iou"], "baseline_mse": r["baseline_mse"],
           "ratio": r["ratio"]}
    default = {"mse": 0.0, "iou": 1.0, "baseline_mse": 52.0, "ratio": 0.0}
    return _result(
        "step_check_equal_boxes", "step check S5 (step_errors)",
        _pick(expected, default), got, STEP_TOL,
        "The plan boxes equal the real boxes, so the MSE is 0 and the IoU "
        "is 1. The box MSE is the sum of the squared errors of the four "
        "coordinates (`bbox_mse` in plan_score.py), averaged over the "
        "object-frames. The box moves on a curve with x = 0, 1, 4, 9, 16, "
        "25. On the 4 inner frames the straight line is 4, 6, 6 and 4 px "
        "off in x1 and in x2. That gives (32 + 72 + 72 + 32) / 4 = 52. The "
        "ratio is 0 / 52 = 0.")


def step_check_straight_line(expected=None):
    real = _boxes([0, 10, 20, 30])
    plan = _boxes([0, 12, 22, 30])
    r = pc.step_errors(plan, real)
    got = {"mse": r["mse"], "iou": r["iou"], "baseline_mse": r["baseline_mse"],
           "ratio": r["ratio"]}
    default = {"mse": 8.0, "iou": 2.0 / 3.0, "baseline_mse": 0.0,
               "ratio": None}
    return _result(
        "step_check_straight_line", "step check S5 (step_errors)",
        _pick(expected, default), got, STEP_TOL,
        "The real box moves on a straight line, so the linear baseline is "
        "exact and its MSE is 0. The ratio divides by 0 and is None. The box "
        "MSE is the sum of the squared errors of the four coordinates "
        "(`bbox_mse` in plan_score.py). The plan is 2 px late in x on both "
        "inner frames, so x1 and x2 are each 2 px off. That gives 2^2 + 2^2 "
        "= 8 for the MSE and 80 / 120 = 2/3 for the IoU.")


# 8. plan validity

def _motion_model():
    """The step bound of a box that moves 10 px a frame."""
    return pv.motion_model(np.array([_box(x) for x in range(0, 60, 10)]),
                           percentile=100.0)


def _violations(boxes):
    return pc.violations(np.array(boxes, dtype=np.float64), _motion_model())


def plan_validity_clean(expected=None):
    got = _violations([_box(x) for x in (10, 20, 30, 40, 50, 60)])
    default = {"teleport": 0, "flicker": 0, "malformed": 0, "offcanvas": 0}
    return _result(
        "plan_validity_clean", "plan validity (violations)",
        _pick(expected, default), got, 0.0,
        "The box moves 10 px a frame inside the canvas. No rule fires.")


def plan_validity_teleport(expected=None):
    got = _violations([_box(x) for x in (10, 20, 30, 40, 50, 250)])
    default = {"teleport": 1, "flicker": 0, "malformed": 0, "offcanvas": 0}
    return _result(
        "plan_validity_teleport", "plan validity (violations)",
        _pick(expected, default), got, 0.0,
        "The box moves 10 px a frame, then jumps 200 px across the 300 px "
        "canvas in one step. The step bound is 10 px, so that one step is a "
        "teleport. The other rules stay silent.")


def plan_validity_malformed(expected=None):
    boxes = [[10.0, 10.0, 30.0, 30.0], [30.0, 10.0, 10.0, 30.0],
             [10.0, 10.0, 30.0, 30.0]]
    got = _violations(boxes)
    default = {"teleport": 0, "flicker": 0, "malformed": 1, "offcanvas": 0}
    return _result(
        "plan_validity_malformed", "plan validity (violations)",
        _pick(expected, default), got, 0.0,
        "The box of frame 1 has x2 below x1, so it is malformed. Its centre "
        "stays where it was, so no step is a teleport.")


WORLDS_BEFORE_RELATION = [
    triplet_perfect, triplet_no_prediction, triplet_swapped,
    triplet_ranked_wrong_in_the_middle,
    pair_ap_perfect_per_clip, pair_ap_perfect_pooled,
    pair_ap_equal_scores_per_clip, pair_ap_equal_scores_pooled,
    naming_planted, naming_two_predicates_one_name]
WORLDS_AFTER_RELATION = [
    successor_hypercube, successor_flip, successor_random,
    planning_known_length, planning_unreachable,
    step_check_equal_boxes, step_check_straight_line,
    plan_validity_clean, plan_validity_teleport, plan_validity_malformed]


def default_worlds(relation_path=RELATION_WORLDS):
    """The worlds in the order of this module, with the relation worlds
    read from `relation_path`."""
    return (WORLDS_BEFORE_RELATION + relation_worlds(relation_path)
            + WORLDS_AFTER_RELATION)


WORLDS = default_worlds()


# the runner

def run_worlds(worlds=None):
    """The result of each world. A world that stops is a failure with its
    error in `why`."""
    results = []
    for world in (WORLDS if worlds is None else worlds):
        try:
            results.append(world())
        except (Exception, SystemExit) as error:
            results.append(_result(
                world.__name__, "not run", None,
                "error", TOL, "The world stopped. %s: %s"
                % (type(error).__name__, error)))
    return results


def _parts(value, at_most, at_least, prefix=""):
    """The `key=value` texts of a dict. A nested key gets a dotted name. A
    bound key shows `<=` or `>=` in place of `=`."""
    parts = []
    for key, item in value.items():
        if isinstance(item, dict):
            parts += _parts(item, at_most, at_least, prefix + key + ".")
        else:
            sign = "<=" if key in at_most else ">=" if key in at_least else "="
            parts.append("%s%s%s%s" % (prefix, key, sign, _cell(item)))
    return parts


def _cell(value, at_most=(), at_least=()):
    """The text of an `expected` or `got` value in a table cell."""
    if isinstance(value, dict):
        return "; ".join(_parts(value, at_most, at_least))
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_cell(v) for v in value) + "]"
    if isinstance(value, float):
        return "%.6g" % value
    return str(value)


def _escape(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def _counts(results):
    """`(n_pass, n_fail, n_skipped)`. A skipped world has `pass` None."""
    n_pass = sum(1 for r in results if r["pass"] is True)
    n_skipped = sum(1 for r in results if r["pass"] is None)
    return n_pass, len(results) - n_pass - n_skipped, n_skipped


def markdown(results):
    """The table of the results and a line with the counts."""
    n_pass, n_fail, n_skipped = _counts(results)
    lines = ["# Dummy worlds", "",
             "Each row is one small world with a known answer. The scorer "
             "of the project runs on it. The table shows the expected value, "
             "the measured value and the verdict. Every random world uses "
             "seed %d." % SEED, "",
             "| world | metric | expected | got | pass | why |",
             "|---|---|---|---|---|---|"]
    for r in results:
        if r["pass"] is None:
            cells = [r["world"], r["metric"], "-", "-", "skipped", r["why"]]
        else:
            cells = [r["world"], r["metric"],
                     _cell(r["expected"], r["at_most"], r["at_least"]),
                     _cell(r["got"]), "yes" if r["pass"] else "no", r["why"]]
        lines.append("| " + " | ".join(_escape(c) for c in cells) + " |")
    total = "%d of %d worlds pass" % (n_pass, len(results))
    if n_skipped:
        total += ", %d skipped (resource missing)" % n_skipped
    lines += ["", total + ".", ""]
    return "\n".join(lines)


def write_outputs(results, out_dir):
    """Write `dummy_worlds.md` and `dummy_worlds.json` into `out_dir`.
    `all_pass` is true when every world ran and passed."""
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    n_pass, n_fail, n_skipped = _counts(results)
    doc = {"seed": SEED, "n_worlds": len(results), "n_pass": n_pass,
           "n_fail": n_fail, "n_skipped": n_skipped,
           "all_pass": n_fail == 0 and n_skipped == 0, "worlds": results}
    with open(os.path.join(out_dir, OUT_JSON), "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    with open(os.path.join(out_dir, OUT_MD), "w") as f:
        f.write(markdown(results))
    return doc


def main(argv=None, worlds=None):
    """Run the worlds and write the files. The result is the exit code: 1
    when a world fails or stops, else 0. A skipped world does not fail."""
    global WORKDIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True,
                    help="the folder for the .md and .json files")
    ap.add_argument("--relation-worlds", default=RELATION_WORLDS,
                    help="the worlds file of relation matching")
    args = ap.parse_args(argv)
    if worlds is None:
        worlds = default_worlds(args.relation_worlds)
    out = os.path.abspath(args.out)
    if not os.path.isdir(out):
        os.makedirs(out)
    WORKDIR = out
    try:
        results = run_worlds(worlds)
    finally:
        WORKDIR = None
    doc = write_outputs(results, out)
    for r in results:
        label = {True: "PASS", False: "FAIL", None: "SKIP"}[r["pass"]]
        print("%s %s" % (label, r["world"]))
    print("%d pass, %d fail, %d skipped. Wrote %s and %s in %s." % (
        doc["n_pass"], doc["n_fail"], doc["n_skipped"], OUT_MD, OUT_JSON,
        args.out))
    return 1 if doc["n_fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
