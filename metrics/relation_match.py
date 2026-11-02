#!/usr/bin/env python3
"""The relation matching of the supervisors (2026-09-15).

A relation is scored by the objects that take part in it, not by its name.
The matching pairs estimated and true relations one to one, with the largest
total Jaccard similarity (an assignment problem). Two scores come out:
`mean_matched_similarity` divides by the matched pairs, and
`coverage_weighted_score` divides by the larger set, so that it charges for
both silence and noise. The record is `notes/thesis/SUPERVISOR.md` section 4.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))


def _participants(relation, ordered):
    """The objects of a relation: a set, or a tuple when `ordered`."""
    if ordered:
        return tuple(relation)
    return frozenset(relation)


def clean(relations, ordered=False):
    """Each relation once, and no relation of one object with itself."""
    out, seen = [], set()
    for rel in relations:
        rel = tuple(rel)
        if len(set(rel)) < len(rel):
            continue
        key = _participants(rel, ordered)
        if key in seen:
            continue
        seen.add(key)
        out.append(rel)
    return out


def similarity(estimated, truth, ordered=False):
    """The Jaccard index of the objects of two relations. It is 1.0 only
    when the same objects take part, and only those."""
    if not estimated and not truth:
        # Two empty relations do not score a free 1.0.
        raise ValueError("two empty relations have no similarity")
    if ordered:
        return 1.0 if tuple(estimated) == tuple(truth) else 0.0
    est_objs = _participants(estimated, False)
    true_objs = _participants(truth, False)
    union = est_objs | true_objs
    if not union:
        raise ValueError("two empty relations have no similarity")
    return float(len(est_objs & true_objs)) / float(len(union))


def _assign(cost):
    """Minimum-cost one-to-one assignment, from `planner/plan_score.py`."""
    from planner.plan_score import _assign as project_assign
    return project_assign(cost)


def match(estimated, truth, ordered=False):
    """The one-to-one pairing with the largest total similarity, as a list
    of (index in estimated, index in truth, similarity)."""
    import numpy as np
    if not estimated or not truth:
        return []
    sims = np.zeros((len(estimated), len(truth)), dtype=float)
    for i, e in enumerate(estimated):
        for j, t in enumerate(truth):
            try:
                sims[i, j] = similarity(e, t, ordered=ordered)
            except ValueError:
                sims[i, j] = 0.0
    # The solver minimises, and the record asks to maximise.
    rows, cols = _assign(-sims)
    return [(int(i), int(j), float(sims[i, j])) for i, j in zip(rows, cols)]


def mean_matched_similarity(estimated, truth, ordered=False):
    """The mean similarity of the matched pairs, the metric of the record.
    It does not charge for unmatched relations."""
    pairs = match(estimated, truth, ordered=ordered)
    if not pairs:
        return 0.0
    return sum(s for _, _, s in pairs) / float(len(pairs))


def coverage_weighted_score(estimated, truth, ordered=False):
    """The total similarity of the matched pairs, divided by the larger of
    the two sets. An empty truth is refused."""
    if not truth:
        raise ValueError("an empty truth set cannot be scored")
    pairs = match(estimated, truth, ordered=ordered)
    total = sum(s for _, _, s in pairs)
    return total / float(max(len(estimated), len(truth)))


def report(estimated, truth, ordered=False):
    """Both scores and the counts behind them, for a caller that writes prose."""
    pairs = match(estimated, truth, ordered=ordered)
    return {
        "n_estimated": len(estimated),
        "n_truth": len(truth),
        "n_matched": len(pairs),
        "mean_matched_similarity": (mean_matched_similarity(
            estimated, truth, ordered=ordered)),
        "coverage_weighted_score": (coverage_weighted_score(
            estimated, truth, ordered=ordered) if truth else None),
        "ordered": ordered,
    }
