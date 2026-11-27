"""Tests for the hyperparameter search of 2026-11-27.

`runs/experiments/search_2026_11_27/make_configs.py` draws 12
configurations from the grid of P, U, zero-suppression, the temperature
schedule and the learning rate, with one seed, so the same seed always
draws the same 12 configurations. This module imports nothing heavy, so
the tests run without TensorFlow.
"""

import importlib.util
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
        a = make_configs.draw_configs(n=12, seed=0)
        b = make_configs.draw_configs(n=12, seed=0)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 12)

    def test_a_different_seed_draws_other_configs(self):
        a = make_configs.draw_configs(n=12, seed=0)
        b = make_configs.draw_configs(n=12, seed=1)
        self.assertNotEqual(a, b)

    def test_every_config_carries_its_draw_index_as_the_training_seed(self):
        configs = make_configs.draw_configs(n=12, seed=0)
        self.assertEqual([c["index"] for c in configs], list(range(12)))

    def test_every_config_records_the_seed_it_was_drawn_with(self):
        configs = make_configs.draw_configs(n=12, seed=0)
        self.assertTrue(all(c["seed_source"] == 0 for c in configs))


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
        config = {"P": 10, "U": 20, "lr": 0.001, "zerosuppress": 0.0,
                  "zerosuppress_delay": None, "keep_best_from": 0,
                  "max_temperature": 1.0, "min_temperature": 0.7, "index": 5}
        args = make_configs.to_arm_args(config)
        self.assertIn("SEED=5", args)


class ConfigsJsonOnDisk(unittest.TestCase):
    """configs.json is a committed file that make_configs.py makes. It
    must match a fresh draw with its own recorded seed, so nobody edits
    it by hand."""

    def test_the_committed_file_matches_a_fresh_draw(self):
        path = os.path.join(SEARCH_DIR, "configs.json")
        with open(path) as f:
            data = json.load(f)
        fresh = make_configs.draw_configs(n=len(data["configs"]), seed=data["seed"])
        self.assertEqual(data["configs"], fresh)

    def test_the_file_holds_twelve_configs(self):
        path = os.path.join(SEARCH_DIR, "configs.json")
        with open(path) as f:
            data = json.load(f)
        self.assertEqual(len(data["configs"]), 12)


if __name__ == "__main__":
    unittest.main()
