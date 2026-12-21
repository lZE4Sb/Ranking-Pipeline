"""Bootstrap checks: config, seeding and grouped CatBoost training on CPU."""

import random

import numpy as np
import pytest
from catboost import CatBoostRanker, Pool

from main import load_config
from src.env import seed_everything


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_config(cfg):
    """The real config.yaml loads and its parameters have the expected types."""
    assert isinstance(cfg.general.seed, int)
    assert isinstance(cfg.general.debug, bool)


def test_seed():
    """The same seed reproduces Python and NumPy sequences."""
    seed_everything(42)
    py_first = [random.random() for _ in range(10)]
    seed_everything(42)
    assert py_first == [random.random() for _ in range(10)]

    seed_everything(7)
    np_first = np.random.rand(10)
    seed_everything(7)
    np.testing.assert_array_equal(np_first, np.random.rand(10))


def test_catboost_ranker_cpu(cfg):
    """Grouped CatBoostRanker trains on CPU and is reproducible per seed."""
    X = [[0.1, 1], [0.5, 0], [0.9, 1], [0.8, 0], [0.2, 1], [0.6, 1]]
    y = [0, 1, 2, 2, 0, 1]
    group_id = [10, 10, 10, 20, 20, 20]

    def fit_predict():
        pool = Pool(data=X, label=y, group_id=group_id)
        model = CatBoostRanker(
            loss_function="QuerySoftMax",
            task_type="CPU",
            iterations=5,
            depth=2,
            thread_count=1,
            random_seed=cfg.general.seed,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(pool)
        return model.predict(X)

    first = fit_predict()
    second = fit_predict()

    assert len(first) == 6
    np.testing.assert_allclose(first, second)
