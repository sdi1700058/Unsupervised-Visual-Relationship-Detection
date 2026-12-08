"""Tests for the configurations of the search of 2026-12-07.

`runs/experiments/search_2026_12_07/make_configs.py` keeps the 12
configurations of the search of 2026-11-27 as the indexes 0 to 11, and it
adds 12 more from a second balanced draw as the indexes 12 to 23.
"""

import importlib.util
import itertools
import json
import os
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir))
NEW_DIR = os.path.join(ROOT, "runs", "experiments", "search_2026_12_07")
OLD_DIR = os.path.join(ROOT, "runs", "experiments", "search_2026_11_27")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


make_configs = _load("_search1207_make_configs",
                     "runs/experiments/search_2026_12_07/make_configs.py")

KNOBS = ("P", "U", "zerosuppress", "zerosuppress_delay", "max_temperature",
         "min_temperature", "lr")


def _point(config):
    return tuple(config[k] for k in KNOBS)


def _binary(config):
    return (int(config["zerosuppress"] > 0),
            int(config["max_temperature"] > 1.0),
            int(config["lr"] < 0.001))


def _count(values):
    out = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out


class Data(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = make_configs.build()
        cls.configs = cls.data["configs"]
        with open(os.path.join(OLD_DIR, "configs.json")) as f:
            cls.old = json.load(f)["configs"]

    def test_there_are_twenty_four_configurations_in_index_order(self):
        self.assertEqual([c["index"] for c in self.configs], list(range(24)))

    def test_the_first_twelve_are_those_of_the_search_of_2026_11_27(self):
        for new, old in zip(self.configs[:12], self.old):
            self.assertEqual(_point(new), _point(old))
            self.assertEqual(new["index"], old["index"])
        self.assertTrue(self.configs[0].get("anchor"))
        self.assertEqual(sum(1 for c in self.configs if c.get("anchor")), 1)

    def test_no_point_runs_twice(self):
        points = [_point(c) for c in self.configs]
        self.assertEqual(len(set(points)), 24)

    def _balanced(self, configs, n_value, n_binary, n_pair):
        for key in ("P", "U"):
            self.assertEqual(set(_count(c[key] for c in configs).values()),
                             {n_value}, key)
        bits = [_binary(c) for c in configs]
        for position in range(3):
            self.assertEqual(set(_count(b[position] for b in bits).values()),
                             {n_binary})
        for a, b in itertools.combinations(range(3), 2):
            cells = _count((x[a], x[b]) for x in bits)
            self.assertEqual(len(cells), 4)
            self.assertEqual(set(cells.values()), {n_pair})

    def test_all_twenty_four_are_balanced(self):
        self._balanced(self.configs, 8, 12, 6)

    def test_each_half_is_balanced_on_its_own(self):
        self._balanced(self.configs[:12], 4, 6, 3)
        self._balanced(self.configs[12:], 4, 6, 3)

    def test_the_zero_suppression_arms_count_from_epoch_333(self):
        for c in self.configs:
            if c["zerosuppress"] > 0:
                self.assertEqual(c["keep_best_from"], 333)
                self.assertEqual(c["zerosuppress_delay"], 0.3333)
            else:
                self.assertEqual(c["keep_best_from"], 0)
                self.assertIsNone(c["zerosuppress_delay"])

    def test_the_file_records_the_plan_of_the_search(self):
        d = self.data
        self.assertEqual(d["epoch"], 1000)
        self.assertEqual(d["long_epoch"], 3000)
        self.assertEqual(d["kit_indexes"], list(range(12)))
        self.assertEqual(d["stage2_top"], 3)
        self.assertEqual(d["stage2_seeds"], [100, 101])
        self.assertEqual(d["long_seed"], 200)
        self.assertEqual(d["seed"], 0)
        self.assertIn("second_seed", d)
        for c in self.configs[12:]:
            self.assertEqual(c["seed_source"], d["second_seed"])

    def test_a_fresh_draw_gives_the_committed_file(self):
        with open(os.path.join(NEW_DIR, "configs.json")) as f:
            self.assertEqual(json.load(f), make_configs.build())


class ArmArgs(unittest.TestCase):

    def setUp(self):
        self.data = make_configs.build()

    def test_a_zero_suppression_arm_at_3000_epochs_counts_from_1000(self):
        zs = [c for c in self.data["configs"] if c["zerosuppress"] > 0][0]
        words = make_configs.to_arm_args(zs, epoch=3000).split()
        self.assertIn("KEEP_BEST_FROM=1000", words)
        self.assertIn("KEEP_BEST_FROM=333", make_configs.to_arm_args(zs).split())

    def test_the_seed_word_is_the_index_or_the_given_seed(self):
        c = self.data["configs"][5]
        self.assertEqual(make_configs.to_arm_args(c).split()[-1], "SEED=5")
        self.assertEqual(make_configs.to_arm_args(c, seed=101).split()[-1],
                         "SEED=101")

    def test_kit3d_lines_hold_only_the_kit_indexes(self):
        lines = make_configs.arm_args_lines(self.data, dataset="kit3d")
        self.assertEqual([int(l.split("\t")[0]) for l in lines], list(range(12)))
        lines = make_configs.arm_args_lines(self.data, dataset="se")
        self.assertEqual(len(lines), 24)

    def test_each_line_holds_the_index_the_u_and_the_words(self):
        line = make_configs.arm_args_lines(self.data, indexes=[4])[0]
        index, u, words = line.split("\t")
        self.assertEqual(int(index), 4)
        self.assertEqual(int(u), self.data["configs"][4]["U"])
        self.assertIn("U=%s" % u, words.split())


if __name__ == "__main__":
    unittest.main()
