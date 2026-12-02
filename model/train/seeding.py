"""Seed every random draw of one training run.

`model/train/strips.py` reads `SEED` from the environment and calls
`seed_all` before it builds the model. This module imports nothing from
the `model` package, and it imports TensorFlow only inside `seed_all`, so
the module loads even where TensorFlow is not installed.
"""

import random


def seed_all(seed):
    """Seed `random`, numpy and TensorFlow 1.15 with the same seed.

    The call seeds TensorFlow only when the import of TensorFlow
    succeeds. Two calls with the same seed give the same draws from
    `random` and from numpy. The function returns the seed, as an int.
    """
    seed = int(seed)
    random.seed(seed)

    import numpy as np
    np.random.seed(seed)

    try:
        import tensorflow as tf
    except ImportError:
        return seed
    tf.set_random_seed(seed)
    return seed
