"""Tests for model/train/seeding.py and the seed record in aux.json.

Training had no seed before this file (measured 2026-11-27: no seed call
in model/). `seed_all` seeds `random`, numpy and TensorFlow, so the same
seed gives the same draws. `model/train/strips.py` reads SEED from the
environment, calls `seed_all`, and adds the seed to `default_parameters`,
so that `aux.json` records it under `parameters` -> `seed`
(`model/model.py`, `Network._save`).
"""

import json
import os
import random
import tempfile
import unittest

import numpy as np

from model.train.seeding import seed_all


class SeedAllIsDeterministic(unittest.TestCase):

    def test_the_same_seed_gives_the_same_draws(self):
        seed_all(3)
        a_random = random.random()
        a_numpy = np.random.rand(4).tolist()

        seed_all(3)
        b_random = random.random()
        b_numpy = np.random.rand(4).tolist()

        self.assertEqual(a_random, b_random)
        self.assertEqual(a_numpy, b_numpy)

    def test_a_different_seed_gives_other_draws(self):
        seed_all(3)
        a_random = random.random()
        a_numpy = np.random.rand(4).tolist()

        seed_all(4)
        b_random = random.random()
        b_numpy = np.random.rand(4).tolist()

        self.assertNotEqual(a_random, b_random)
        self.assertNotEqual(a_numpy, b_numpy)


class AuxJsonRecordsTheSeed(unittest.TestCase):
    """The function that writes the parameters is `Network._save`
    (`model/model.py`), called through the public method `save`."""

    def test_the_parameter_record_holds_the_seed(self):
        import model.model as mm

        class FakeKerasNet(object):
            input_shape = (None, 4)

            def save_weights(self, path):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            net = mm.Network(tmp, parameters={"seed": 3, "U": 40})
            net.net = FakeKerasNet()
            net.save()
            with open(os.path.join(tmp, "aux.json")) as f:
                data = json.load(f)
            self.assertEqual(data["parameters"]["seed"], 3)


class StripsReadsTheSeedFromTheEnvironment(unittest.TestCase):
    """strips.py reads SEED, calls seed_all, and records the seed, without
    a full training run."""

    def _clear_seed_env(self):
        old = os.environ.pop("SEED", None)
        self.addCleanup(lambda: old is not None and os.environ.__setitem__("SEED", old))

    def test_a_seed_in_the_environment_is_recorded_in_default_parameters(self):
        import model.train.strips as strips

        self._clear_seed_env()
        os.environ["SEED"] = "7"
        try:
            got = strips._seed_from_env()
        finally:
            del os.environ["SEED"]
        self.assertEqual(got, 7)
        self.assertEqual(strips.default_parameters["seed"], 7)
        del strips.default_parameters["seed"]

    def test_no_seed_in_the_environment_leaves_the_parameters_unchanged(self):
        import model.train.strips as strips

        self._clear_seed_env()
        self.assertIsNone(strips._seed_from_env())
        self.assertNotIn("seed", strips.default_parameters)


if __name__ == "__main__":
    unittest.main()
