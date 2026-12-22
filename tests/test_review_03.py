"""Дополнительные проверки для e0c0e3b. Для запуска поместить в tests/.
Пять отрицательных случаев фиксируют предложенные ограничения публичного API.
"""
import polars as pl
import pytest

from main import load_config, run_baselines
from src.metrics import ndcg_at_k, recall_at_k


def example():
    predictions = pl.DataFrame({
        "request_id": ["q", "q"], "item_id": ["a", "b"], "score": [2., 1.]
    })
    judgments = pl.DataFrame({
        "request_id": ["q", "q"], "item_id": ["a", "b"], "label": [2, 1]
    })
    return predictions, judgments


def test_same_split_allowed():
    p, j = example()
    p = p.with_columns(split=pl.lit("test"))
    j = j.with_columns(split=pl.lit("test"))
    assert recall_at_k(["q"], p, j, 1).value == pytest.approx(0.5)


@pytest.mark.parametrize("pred_split", ["train", None])
def test_split_mismatch_or_null_rejected(pred_split):
    p, j = example()
    p = p.with_columns(split=pl.lit(pred_split, dtype=pl.String))
    j = j.with_columns(split=pl.lit("test"))
    with pytest.raises(ValueError):
        recall_at_k(["q"], p, j, 1)


@pytest.mark.parametrize("labels", [[-1, 2], [1024, 0]])
def test_ndcg_rejects_negative_or_overflowing_gain(labels):
    p, j = example()
    j = j.with_columns(label=pl.Series(labels))
    with pytest.raises(ValueError):
        ndcg_at_k(["q"], p, j, 1)


def test_baselines_reject_reversed_scale():
    cfg = load_config()
    cfg.data.labels = {"Irrelevant": 2, "Partial": 1, "Exact": 0}
    with pytest.raises(ValueError):
        run_baselines(cfg)
