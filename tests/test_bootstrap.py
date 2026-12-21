"""Bootstrap checks: config, seeding and grouped CatBoost training on CPU."""

import random

import numpy as np
import pytest
from catboost import CatBoostRanker, Pool

from main import load_config
from src.env import seed_everything


def test_real_config():
    """The real config.yaml loads and its parameters have the expected types."""
    cfg = load_config()
    assert type(cfg.general.seed) is int
    assert type(cfg.general.debug) is bool


@pytest.mark.parametrize("seed", [0, 4294967295])
def test_config_accepts_valid_seed(tmp_path, seed):
    path = tmp_path / "config.yaml"
    path.write_text(f"general:\n  seed: {seed}\n  debug: false\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.general.seed == seed


@pytest.mark.parametrize(
    "yaml_text, exc, field",
    [
        ("general:\n  seed: true\n  debug: false\n", TypeError, "general.seed"),
        ("general:\n  seed: false\n  debug: false\n", TypeError, "general.seed"),
        ('general:\n  seed: "42"\n  debug: false\n', TypeError, "general.seed"),
        ("general:\n  seed: -1\n  debug: false\n", ValueError, "general.seed"),
        ("general:\n  seed: 4294967296\n  debug: false\n", ValueError, "general.seed"),
        ('general:\n  seed: 42\n  debug: "false"\n', TypeError, "general.debug"),
    ],
)
def test_config_rejects_invalid_values(tmp_path, yaml_text, exc, field):
    path = tmp_path / "config.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(exc) as excinfo:
        load_config(path)
    assert field in str(excinfo.value)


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


def test_catboost_ranker_cpu():
    """Grouped CatBoostRanker trains on CPU and is reproducible per seed."""
    seed = load_config().general.seed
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
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(pool)
        return model.predict(X)

    first = fit_predict()
    second = fit_predict()

    for scores in (first, second):
        assert scores.shape == (len(X),)
        assert np.isfinite(scores).all()
    np.testing.assert_allclose(first, second, equal_nan=False)
