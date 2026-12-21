"""Регрессионные проверки для Ranking-Pipeline, исходная ревизия 26eb23c.

Поместить файл в tests/ и выполнить python -m pytest -q tests/test_review_02.py.
Тесты описывают желаемое поведение. На исходной ревизии часть проверок падает.
"""

import polars as pl
import pytest
from omegaconf import OmegaConf

from main import load_config, run_synthetic
from src.data import (
    assign_splits,
    filter_history,
    make_synthetic_dataset,
    split_labeled_table,
    validate_candidates,
    validate_judgments,
    validate_requests,
)


@pytest.fixture
def ds():
    return make_synthetic_dataset(seed=42)


def test_normalized_query_kept_together(ds):
    requests = ds.requests.with_columns(
        pl.when(pl.col("request_id") == "r1")
        .then(pl.lit("   RED SHOES  "))
        .otherwise(pl.col("query_text"))
        .alias("query_text")
    )
    parts = assign_splits(requests, seed=42, group_column="query_text")
    by_id = dict(parts.select("request_id", "split").iter_rows())
    assert by_id["r1"] == by_id["r2"]


def test_explicit_missing_group_column_rejected(ds):
    with pytest.raises((ValueError, KeyError)):
        assign_splits(ds.requests, seed=42, group_column="query_typo")


def test_provided_can_group_by_id(ds):
    parts = assign_splits(ds.requests.select("request_id"), seed=42, group_column=None)
    assert parts.height == ds.requests.height
    assert parts["request_id"].n_unique() == parts.height


def test_nonfinite_fraction_rejected(ds):
    with pytest.raises(ValueError):
        assign_splits(ds.requests, seed=42, validation_fraction=float("nan"))


def test_history_rejects_text_time():
    events = pl.DataFrame({
        "user_id": ["u"] * 3,
        "item_id": ["a", "b", "c"],
        "event_type": ["view"] * 3,
        "ts": ["5", "10", "100"],
    })
    with pytest.raises((TypeError, ValueError)):
        filter_history(events, "20")


def test_external_label_has_canonical_name(ds):
    table = ds.judgments.rename({"label": "relevance"}).with_columns(pl.lit(1).alias("f"))
    candidates, judgments = split_labeled_table(table, label_col="relevance")
    assert candidates.columns == ["request_id", "item_id", "f"]
    assert judgments.equals(ds.judgments)
    validate_judgments(judgments, ds.requests, ds.labels.values(), ds.catalog)


@pytest.mark.parametrize("target", ["label", "relevance"])
def test_explicit_target_is_not_a_feature(ds, target):
    table = ds.judgments.rename({"label": target}) if target != "label" else ds.judgments
    with pytest.raises(ValueError):
        split_labeled_table(table, label_col=target, feature_cols=[target])


def test_nondefault_adapter_never_silently_runs_synthetic(tmp_path):
    cfg = load_config()
    cfg.data.adapter = "missing_adapter_02"
    path = tmp_path / "config.yaml"
    OmegaConf.save(cfg, path)
    with pytest.raises((ValueError, NotImplementedError)):
        run_synthetic(load_config(path))


def test_synthetic_labels_cannot_silently_change_meaning(tmp_path):
    cfg = load_config()
    cfg.data.labels = {"Irrelevant": 2, "Partial": 1, "Exact": 0}
    path = tmp_path / "config.yaml"
    OmegaConf.save(cfg, path)
    with pytest.raises(ValueError):
        run_synthetic(load_config(path))


def test_blank_search_query_rejected(ds):
    bad = ds.requests.with_columns(pl.lit("   ").alias("query_text"))
    with pytest.raises(ValueError):
        validate_requests(bad, require_query_text=True)


def test_blank_item_rejected_in_provided(ds):
    bad = ds.candidates.head(1).with_columns(pl.lit(" ").alias("item_id"))
    with pytest.raises(ValueError):
        validate_candidates(bad, ds.requests, catalog=None)


def test_empty_request_keeps_known_positive():
    cfg = load_config()
    cfg.general.seed = 42
    cfg.general.debug = False
    result = run_synthetic(cfg)
    row = result["empty_with_positive"]
    assert row["request_id"] == "r3"
    assert row["positive_items"] == ["i10"]
    assert result["summary"][row["split"]]["empty_outputs"] == 1
    assert sum(s["missed_positives"] for s in result["summary"].values()) == 2
