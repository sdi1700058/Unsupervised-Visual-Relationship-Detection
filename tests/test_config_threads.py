"""FOSAE_THREADS sets the CPU threads of the TensorFlow session."""
import os
import unittest
from unittest import mock

from model import config


class CpuThreadsTest(unittest.TestCase):
    def test_default_is_one(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FOSAE_THREADS", None)
            self.assertEqual(config.cpu_threads(), 1)

    def test_value_from_the_environment(self):
        with mock.patch.dict(os.environ, {"FOSAE_THREADS": "8"}):
            self.assertEqual(config.cpu_threads(), 8)

    def test_zero_stops(self):
        with mock.patch.dict(os.environ, {"FOSAE_THREADS": "0"}):
            with self.assertRaises(ValueError):
                config.cpu_threads()


if __name__ == "__main__":
    unittest.main()
