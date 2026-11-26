"""Tests of planner/sas.py. The planner tests run Fast Downward on a toy task."""

import os
import shutil
import tempfile
import unittest

import numpy as np

from planner import sas
from planner.pddl.planner import find_fast_downward, write_domain, write_problem

FD = find_fast_downward()
# Weakest-precondition operators, as planner/pddl/planner.py writes them:
# the precondition holds only the bits that the effect changes.
OPS = [{"pre": {0: 0}, "add": [0], "del": [], "count": 1},
       {"pre": {0: 1, 1: 0}, "add": [1], "del": [0], "count": 1},
       {"pre": {2: 0}, "add": [2], "del": [], "count": 1}]


class ConfigTests(unittest.TestCase):
    def test_exit_code_12_means_the_search_space_is_exhausted(self):
        # Fast Downward 24.06 exits with 12 when a search stops without a
        # plan and without a limit (src/search/planner.cc). A* stops this
        # way only after it expands every reachable state.
        self.assertEqual(sas.REASONS[12], "exhausted")

    def test_merge_and_shrink_is_the_search_of_latplan(self):
        flag, search = sas.CONFIG["mands"]
        self.assertEqual(flag, "--search")
        self.assertTrue(search.startswith("astar(merge_and_shrink("))
        for part in ("shrink_bisimulation(greedy=false)", "merge_sccs(",
                     "goal_relevance()", "dfp()", "total_order()",
                     "max_states=50k", "threshold_before_merge=1"):
            self.assertIn(part, search)


class WriterTests(unittest.TestCase):
    def test_the_file_has_one_variable_for_each_bit(self):
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "t.sas")
            sas.write_sas(path, 3, OPS, np.zeros(3, np.int8),
                          np.array([0, 1, 1], np.int8))
            text = open(path).read()
            self.assertEqual(text.count("begin_variable"), 3)
            self.assertEqual(text.count("begin_operator"), 3)
            self.assertIn("begin_goal\n3\n0 1\n1 0\n2 0\nend_goal", text)
            self.assertIn("op1\n0\n2\n0 0 0 1\n0 1 1 0\n1\nend_operator", text)
            self.assertIn("op2\n0\n1\n0 2 1 0\n1\nend_operator", text)
        finally:
            shutil.rmtree(tmp)


@unittest.skipUnless(FD, "Fast Downward is not built")
class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_each_planner_finds_a_plan_of_length_3(self):
        from planner.pddl.planner import replay
        path = os.path.join(self.tmp, "t.sas")
        goal = np.array([0, 1, 1], np.int8)
        sas.write_sas(path, 3, OPS, np.zeros(3, np.int8), goal)
        for planner in sas.PLANNERS:
            r = sas.run_planner(path, planner, self.tmp, time_limit="60s",
                                memory_limit="2G")
            self.assertTrue(r["found"], planner)
            self.assertEqual(len(r["plan"]), 3, planner)
            self.assertEqual(r["reason"], "found")
            trace = replay(np.zeros(3, np.int8), OPS, r["plan"])
            self.assertEqual(trace[-1].tolist(), goal.tolist(), planner)

    def test_the_sas_file_and_the_translator_agree(self):
        path = os.path.join(self.tmp, "t.sas")
        sas.write_sas(path, 3, OPS, np.zeros(3, np.int8),
                      np.array([0, 1, 1], np.int8))
        direct = sas.run_planner(path, "blind", self.tmp, time_limit="60s",
                                 memory_limit="2G")
        dom, prob = os.path.join(self.tmp, "d.pddl"), os.path.join(self.tmp, "p.pddl")
        write_domain(OPS, 3, dom)
        write_problem(np.zeros(3, np.int8), np.array([0, 1, 1], np.int8), 3, prob)
        via = sas.run_planner([dom, prob], "blind", self.tmp, time_limit="60s",
                              memory_limit="2G")
        self.assertEqual(len(direct["plan"]), len(via["plan"]))
        self.assertEqual(direct["cost"], via["cost"])

    def test_relative_paths_find_the_plan(self):
        sub = os.path.join(self.tmp, "work")
        os.makedirs(sub)
        sas.write_sas(os.path.join(sub, "t.sas"), 3, OPS, np.zeros(3, np.int8),
                      np.array([0, 1, 1], np.int8))
        here = os.getcwd()
        os.chdir(self.tmp)
        try:
            r = sas.run_planner(os.path.join("work", "t.sas"), "blind", "work",
                                time_limit="60s", memory_limit="2G")
        finally:
            os.chdir(here)
        self.assertTrue(r["found"])
        self.assertEqual(len(r["plan"]), 3)

    def test_a_crash_is_not_found(self):
        r = sas.run_planner(os.path.join(self.tmp, "missing.sas"), "blind",
                            self.tmp, time_limit="60s", memory_limit="2G")
        self.assertFalse(r["found"])
        self.assertNotEqual(r["reason"], "found")

    def test_an_unreachable_goal_gives_a_reason(self):
        path = os.path.join(self.tmp, "u.sas")
        sas.write_sas(path, 3, OPS[:1], np.zeros(3, np.int8),
                      np.array([0, 1, 1], np.int8))
        r = sas.run_planner(path, "blind", self.tmp, time_limit="60s",
                            memory_limit="2G")
        self.assertFalse(r["found"])
        self.assertEqual(r["returncode"], 12)
        self.assertEqual(r["reason"], "exhausted")


if __name__ == "__main__":
    unittest.main()
