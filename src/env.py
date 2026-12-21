"""Reproducibility helpers."""

import random

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed the global ``random`` and ``numpy.random`` RNGs.

    ``numpy.random.default_rng`` instances are independent of the global
    ``numpy.random`` state; pass ``seed`` explicitly when creating them.
    """
    random.seed(seed)
    np.random.seed(seed)
