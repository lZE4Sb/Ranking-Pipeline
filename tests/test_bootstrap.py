"""Проверки загрузки: конфиг, seed и групповое обучение CatBoost на CPU."""

import random

import numpy as np
import pytest
from catboost import CatBoostRanker, Pool

from main import load_config
from src.env import seed_everything


def test_real_config():
    """Настоящий config.yaml загружается, параметры имеют ожидаемые типы."""
    cfg = load_config()
    assert type(cfg.general.seed) is int
    assert type(cfg.general.debug) is bool


VALID_DATA_YAML = (
    "data:\n"
    "  adapter: synthetic\n"
    "  task: search\n"
    "  labels:\n"
    "    Irrelevant: 0\n"
    "    Partial: 1\n"
    "    Exact: 2\n"
    "  split:\n"
    "    train_fraction: 0.6\n"
    "    validation_fraction: 0.2\n"
    "    test_fraction: 0.2\n"
    "    debug_fraction: 0.1\n"
    "metrics:\n"
    "  ks: [2, 10]\n"
    "  min_label: 1\n"
    "  names: [recall, mrr, judged, ndcg]\n"
    "  protocols:\n"
    "    judged_pool: [ndcg]\n"
    "    full_catalog: [recall, mrr, judged]\n"
)


@pytest.mark.parametrize("seed", [0, 4294967295])
def test_config_accepts_valid_seed(tmp_path, seed):
    path = tmp_path / "config.yaml"
    path.write_text(
        f"general:\n  seed: {seed}\n  debug: false\n" + VALID_DATA_YAML,
        encoding="utf-8",
    )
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


def test_config_rejects_bad_split_fractions(tmp_path):
    bad = VALID_DATA_YAML.replace("test_fraction: 0.2", "test_fraction: 0.5")
    path = tmp_path / "config.yaml"
    path.write_text("general:\n  seed: 42\n  debug: false\n" + bad, encoding="utf-8")
    with pytest.raises(ValueError, match="sum to 1"):
        load_config(path)


def test_seed():
    """Одинаковый seed воспроизводит последовательности Python и NumPy."""
    seed_everything(42)
    py_first = [random.random() for _ in range(10)]
    seed_everything(42)
    assert py_first == [random.random() for _ in range(10)]

    seed_everything(7)
    np_first = np.random.rand(10)
    seed_everything(7)
    np.testing.assert_array_equal(np_first, np.random.rand(10))


def test_catboost_ranker_cpu():
    """Групповой CatBoostRanker обучается на CPU и воспроизводим по seed."""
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
