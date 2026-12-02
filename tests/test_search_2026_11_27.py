"""Tests for the hyperparameter search of 2026-11-27.

`runs/experiments/search_2026_11_27/make_configs.py` draws 12 balanced
configurations from the grid of P, U, zero-suppression, the temperature
schedule and the learning rate. One seed fixes the order, so the same
seed always draws the same 12 configurations. This module imports
nothing heavy, so the tests run without TensorFlow.
"""

import importlib.util
import itertools
import json
import os
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir))
SEARCH_DIR = os.path.join(ROOT, "runs", "experiments", "search_2026_11_27")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


make_configs = _load("_search_make_configs",
                      "runs/experiments/search_2026_11_27/make_configs.py")

ANCHOR = {"P": 20, "U": 40, "lr": 0.001, "zerosuppress": 0.0,
          "zerosuppress_delay": None, "keep_best_from": 0,
          "max_temperature": 1.0, "min_temperature": 0.7}


def _binary(config):
    """The three two-valued knobs of one configuration, each as 0 or 1."""
    return {"zs": int(config["zerosuppress"] > 0),
            "temp": int(config["max_temperature"] > 1.0),
            "lr": int(config["lr"] < 0.001)}


def _count(configs, key):
    counts = {}
    for c in configs:
        counts[c[key]] = counts.get(c[key], 0) + 1
    return counts


class FullGrid(unittest.TestCase):

    def test_the_full_grid_has_seventy_two_points(self):
        self.assertEqual(len(make_configs.full_grid()), 72)

    def test_every_point_uses_a_value_from_its_own_set(self):
        for point in make_configs.full_grid():
            self.assertIn(point["P"], make_configs.P_VALUES)
            self.assertIn(point["U"], make_configs.U_VALUES)
            self.assertIn(point["lr"], make_configs.LR_VALUES)
            self.assertIn(point["max_temperature"], [1.0, 5.0])


class DrawConfigs(unittest.TestCase):

    def test_the_same_seed_draws_the_same_twelve_configs(self):
        a = make_configs.draw_configs(seed=0)
        b = make_configs.draw_configs(seed=0)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 12)

    def test_a_different_seed_draws_other_configs(self):
        a = make_configs.draw_configs(seed=0)
        b = make_configs.draw_configs(seed=1)
        self.assertNotEqual(a, b)

    def test_every_config_carries_its_draw_index_as_the_training_seed(self):
        configs = make_configs.draw_configs(seed=0)
        self.assertEqual([c["index"] for c in configs], list(range(12)))

    def test_every_config_records_the_seed_it_was_drawn_with(self):
        configs = make_configs.draw_configs(seed=0)
        self.assertTrue(all(c["seed_source"] == 0 for c in configs))


class TheDesignIsBalanced(unittest.TestCase):
    """The same checks hold for every seed, so a seed never gives a lopsided
    draw."""

    SEEDS = range(10)

    def test_each_value_of_p_and_u_appears_four_times(self):
        for seed in self.SEEDS:
            configs = make_configs.draw_configs(seed=seed)
            self.assertEqual(_count(configs, "P"), {10: 4, 20: 4, 40: 4}, seed)
            self.assertEqual(_count(configs, "U"), {20: 4, 40: 4, 80: 4}, seed)

    def test_each_value_of_a_two_valued_knob_appears_six_times(self):
        for seed in self.SEEDS:
            configs = make_configs.draw_configs(seed=seed)
            for knob in ("zs", "temp", "lr"):
                ones = sum(_binary(c)[knob] for c in configs)
                self.assertEqual(ones, 6, (seed, knob))

    def test_no_two_two_valued_knobs_are_locked_together(self):
        """Each of the four cells of a pair of knobs holds three runs."""
        for seed in self.SEEDS:
            configs = make_configs.draw_configs(seed=seed)
            for a, b in itertools.combinations(("zs", "temp", "lr"), 2):
                cells = {}
                for c in configs:
                    key = (_binary(c)[a], _binary(c)[b])
                    cells[key] = cells.get(key, 0) + 1
                self.assertEqual(
                    cells, {(0, 0): 3, (0, 1): 3, (1, 0): 3, (1, 1): 3},
                    (seed, a, b))

    def test_all_eight_corners_of_the_two_valued_knobs_are_run(self):
        for seed in self.SEEDS:
            configs = make_configs.draw_configs(seed=seed)
            corners = set(tuple(sorted(_binary(c).items())) for c in configs)
            self.assertEqual(len(corners), 8, seed)

    def test_the_anchor_is_the_zs0_grid_of_2026_10_30_and_has_index_zero(self):
        for seed in self.SEEDS:
            configs = make_configs.draw_configs(seed=seed)
            anchors = [c for c in configs if c.get("anchor")]
            self.assertEqual(len(anchors), 1, seed)
            self.assertEqual(anchors[0]["index"], 0, seed)
            for key, value in ANCHOR.items():
                self.assertEqual(anchors[0][key], value, (seed, key))

    def test_no_configuration_appears_twice(self):
        for seed in self.SEEDS:
            configs = make_configs.draw_configs(seed=seed)
            keys = set(make_configs.to_arm_args(c, seed=0) for c in configs)
            self.assertEqual(len(keys), 12, seed)

    def test_a_level_of_p_or_u_never_holds_one_value_of_a_knob_only(self):
        """Otherwise the effect of that level hides behind the knob."""
        for seed in self.SEEDS:
            configs = make_configs.draw_configs(seed=seed)
            for level_key in ("P", "U"):
                for level in set(c[level_key] for c in configs):
                    rows = [c for c in configs if c[level_key] == level]
                    for knob in ("zs", "temp", "lr"):
                        values = set(_binary(c)[knob] for c in rows)
                        self.assertEqual(values, {0, 1},
                                         (seed, level_key, level, knob))

    def test_a_pair_of_p_and_u_holds_two_runs_at_most(self):
        for seed in self.SEEDS:
            configs = make_configs.draw_configs(seed=seed)
            pairs = {}
            for c in configs:
                pairs[(c["P"], c["U"])] = pairs.get((c["P"], c["U"]), 0) + 1
            self.assertLessEqual(max(pairs.values()), 2, seed)


class ArmArgs(unittest.TestCase):

    def test_zero_suppression_off_sets_keep_best_from_zero(self):
        config = {"P": 10, "U": 20, "lr": 0.001, "zerosuppress": 0.0,
                  "zerosuppress_delay": None, "keep_best_from": 0,
                  "max_temperature": 1.0, "min_temperature": 0.7, "index": 0}
        args = make_configs.to_arm_args(config)
        self.assertIn("ZEROSUPPRESS=0.0", args)
        self.assertIn("KEEP_BEST_FROM=0", args)
        self.assertNotIn("ZEROSUPPRESS_DELAY", args)

    def test_zero_suppression_on_sets_the_delay_and_keep_best_from(self):
        config = {"P": 10, "U": 20, "lr": 0.001, "zerosuppress": 0.1,
                  "zerosuppress_delay": 0.3333, "keep_best_from": 1000,
                  "max_temperature": 5.0, "min_temperature": 0.5, "index": 9}
        args = make_configs.to_arm_args(config)
        self.assertIn("ZEROSUPPRESS=0.1", args)
        self.assertIn("ZEROSUPPRESS_DELAY=0.3333", args)
        self.assertIn("KEEP_BEST_FROM=1000", args)
        self.assertIn("MAX_TEMPERATURE=5.0", args)
        self.assertIn("MIN_TEMPERATURE=0.5", args)
        self.assertIn("LR=0.001", args)
        self.assertIn("P=10", args)
        self.assertIn("U=20", args)

    def test_the_index_becomes_the_training_seed(self):
        config = dict(ANCHOR, index=5)
        self.assertIn("SEED=5", make_configs.to_arm_args(config))

    def test_a_seed_argument_replaces_the_index_for_the_second_stage(self):
        config = dict(ANCHOR, index=5)
        args = make_configs.to_arm_args(config, seed=100)
        self.assertIn("SEED=100", args)
        self.assertNotIn("SEED=5", args)

    def test_arm_args_lines_filter_by_index_and_replace_the_seed(self):
        data = {"configs": [dict(ANCHOR, index=i) for i in range(4)]}
        lines = make_configs.arm_args_lines(data, indexes=[1, 3], seed=101)
        self.assertEqual([l.split("\t")[0] for l in lines], ["1", "3"])
        self.assertTrue(all(l.endswith("SEED=101") for l in lines))


class ConfigsJsonOnDisk(unittest.TestCase):
    """configs.json is a committed file that make_configs.py makes. It
    must match a fresh draw with its own recorded seed, so nobody edits
    it by hand."""

    def _data(self):
        with open(os.path.join(SEARCH_DIR, "configs.json")) as f:
            return json.load(f)

    def test_the_committed_file_matches_a_fresh_draw(self):
        data = self._data()
        self.assertEqual(data["configs"],
                         make_configs.draw_configs(seed=data["seed"]))

    def test_the_file_holds_twelve_configs_and_the_seed_of_the_draw(self):
        data = self._data()
        self.assertEqual(len(data["configs"]), 12)
        self.assertEqual(data["seed"], 0)

    def test_the_file_records_the_second_stage(self):
        data = self._data()
        self.assertEqual(data["stage2_top"], 2)
        self.assertEqual(data["stage2_seeds"], [100, 101])


if __name__ == "__main__":
    unittest.main()
