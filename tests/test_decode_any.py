"""The batching of the decoder for any latent. TensorFlow is not needed."""

import unittest

import numpy as np

import model.latents.decode_any as dec


class _FakeNet(object):
    def __init__(self):
        self.calls = []

    def decode(self, z):
        self.calls.append(len(z))
        return np.asarray(z) * 2.0


class TestDecodeBoxes(unittest.TestCase):
    def test_batches_keep_the_order_of_the_rows(self):
        net = _FakeNet()
        z = np.arange(10 * 4, dtype=np.int8).reshape(10, 4)
        got = dec.decode_boxes(net, z, batch=3, to_boxes=lambda f: f)
        self.assertEqual(net.calls, [3, 3, 3, 1])
        np.testing.assert_array_equal(got, z.astype(np.float32) * 2.0)

    def test_an_empty_input_stops(self):
        with self.assertRaises(ValueError):
            dec.decode_boxes(_FakeNet(), np.zeros((0, 4)), to_boxes=lambda f: f)


if __name__ == "__main__":
    unittest.main()
