"""Помощники воспроизводимости."""

import random

import numpy as np


def seed_everything(seed: int) -> None:
    """Задать seed глобальным генераторам ``random`` и ``numpy.random``.

    Объекты ``numpy.random.default_rng`` не зависят от глобального состояния
    ``numpy.random`` — передавайте seed им явно при создании.
    """
    random.seed(seed)
    np.random.seed(seed)
