"""Проверки обучения и предсказания CatBoostRanker."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from main import load_config, prepare_dataset, run_ranker_experiment
from src.features import FEATURE_COLUMNS, build_features
from src.ranking import (
    attach_labels_exact,
    extract_feature_matrix,
    fit_catboost_ranker,
    predict_ranker,
    prepare_training_set,
    validate_contiguous_groups,
)


def _tiny_data():
    requests = pl.DataFrame(
        {
            "request_id": ["q1", "q2", "q3"],
            "query_text": ["red shoes", "blue jacket", "green hat"],
        }
    )
    catalog = pl.DataFrame(
        {
            "item_id": ["i1", "i2", "i3", "i4"],
            "title": [
                "red shoes",
                "blue jacket",
                "green hat",
                "red shoes blue",
            ],
        }
    )
    keys = pl.DataFrame(
        {
            "request_id": ["q1", "q1", "q1", "q2", "q2", "q3", "q3"],
            "item_id": ["i1", "i2", "i4", "i2", "i3", "i1", "i3"],
        }
    )
    judgments = pl.DataFrame(
        {
            "request_id": ["q1", "q1", "q1", "q2", "q2", "q3", "q3"],
            "item_id": ["i1", "i2", "i4", "i2", "i3", "i1", "i3"],
            "label": [2, 1, 0, 1, 1, 0, 2],
        }
    )
    features = build_features(keys, requests, catalog)
    return keys, requests, catalog, judgments, features


def _model_cfg(iterations=2, depth=2, thread_count=1):
    return OmegaConf.create(
        {
            "name": "catboost_ranker",
            "loss_function": "QuerySoftMax",
            "iterations": iterations,
            "depth": depth,
            "learning_rate": 0.1,
            "random_seed": 42,
            "task_type": "CPU",
            "thread_count": thread_count,
            "drop_constant_train_groups": True,
        }
    )


def test_prepare_training_set_filters_constant_groups_only_when_enabled():
    _, _, _, judgments, features = _tiny_data()
    filtered = prepare_training_set(
        features,
        judgments,
        feature_names=FEATURE_COLUMNS,
        drop_constant_groups=True,
    )
    assert filtered.rows_before == 7
    assert filtered.rows_after == 5
    assert filtered.groups_before == 3
    assert filtered.groups_after == 2
    assert set(filtered.features["request_id"].to_list()) == {"q1", "q3"}
    assert filtered.features.columns == ["request_id", "item_id", *FEATURE_COLUMNS]
    assert filtered.labels.shape == (5,)

    unfiltered = prepare_training_set(
        features,
        judgments,
        feature_names=FEATURE_COLUMNS,
        drop_constant_groups=False,
    )
    assert unfiltered.rows_after == 7
    assert unfiltered.groups_after == 3


def test_label_join_checks_one_to_one_and_row_counts():
    keys, _, _, judgments, features = _tiny_data()
    with pytest.raises(ValueError, match="row count"):
        attach_labels_exact(features.head(6), judgments)

    missing_pair = judgments.with_columns(
        pl.when((pl.col("request_id") == "q1") & (pl.col("item_id") == "i1"))
        .then(pl.lit("iX"))
        .otherwise(pl.col("item_id"))
        .alias("item_id")
    )
    with pytest.raises(ValueError, match="missing|absent"):
        attach_labels_exact(features, missing_pair)

    with_label_feature = features.with_columns(pl.lit(0).alias("label"))
    with pytest.raises(ValueError, match="label"):
        attach_labels_exact(with_label_feature, judgments)

    duplicate_judg = judgments.vstack(judgments.head(1))
    with pytest.raises(ValueError, match="unique"):
        attach_labels_exact(features, duplicate_judg)


def test_training_set_sorted_and_groups_contiguous():
    _, _, _, judgments, features = _tiny_data()
    training = prepare_training_set(
        features.reverse(),
        judgments.reverse(),
        feature_names=FEATURE_COLUMNS,
        drop_constant_groups=True,
    )
    keys = list(zip(training.features["request_id"], training.features["item_id"]))
    assert keys == sorted(keys)
    validate_contiguous_groups(training.group_ids)
    with pytest.raises(ValueError, match="contiguous"):
        validate_contiguous_groups(["q1", "q2", "q1"])


def test_fit_predict_and_feature_order_invariance():
    _, _, _, judgments, features = _tiny_data()
    training = prepare_training_set(
        features,
        judgments,
        feature_names=FEATURE_COLUMNS,
        drop_constant_groups=False,
    )
    model = fit_catboost_ranker(training, _model_cfg())
    predictions = predict_ranker(model, features, FEATURE_COLUMNS)
    assert predictions.columns == ["request_id", "item_id", "score"]
    assert predictions.height == features.height
    assert np.isfinite(predictions["score"].to_numpy()).all()

    shuffled = features.select(
        ["item_id", *list(reversed(FEATURE_COLUMNS)), "request_id"]
    ).reverse()
    second = predict_ranker(model, shuffled, FEATURE_COLUMNS)
    assert predictions.equals(second)

    with pytest.raises(ValueError, match="missing required feature columns"):
        predict_ranker(model, features.drop("query_coverage"), FEATURE_COLUMNS)

    with pytest.raises(ValueError, match="non-empty"):
        extract_feature_matrix(features, [])


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data" / "wands" / "raw" / "label.csv").exists(),
    reason="Локальные исходники WANDS недоступны",
)
def test_integration_wands_ranker_reference(tmp_path):
    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root / "reports" / "wands_reference.json").read_text(encoding="utf-8"))
    cfg = load_config("configs/wands_ranker.yaml")
    cfg.data.raw_dir = str(root / "data" / "wands" / "raw")
    cfg.data.processed_dir = str(tmp_path / "processed")
    cfg.data.source_mode = "pinned"

    prepared = prepare_dataset(cfg)
    experiment = run_ranker_experiment(cfg, prepared)
    stats = experiment["training_stats"]
    assert stats["train_feature_rows"] == 148754
    assert stats["rows_before"] == 148754
    assert stats["rows_after"] == 148100
    assert stats["groups_before"] == 288
    assert stats["groups_after"] == 275
    assert stats["dropped_groups"] == 13
    assert stats["validation_rows"] == 43403
    assert stats["validation_groups"] == 96
    assert stats["distinct_grade_validation_queries"] == 90

    full = {
        row["method"]: row["value"]
        for row in experiment["summary_records"]
        if row["slice"] == "validation_full" and row["metric"] == "ndcg"
    }
    assert full["constant"] == pytest.approx(
        reference["normal"]["validation"]["constant_ndcg_at_10"], abs=1e-6
    )
    assert full["random"] == pytest.approx(
        reference["normal"]["validation"]["random_ndcg_at_10"], abs=1e-6
    )
    assert full["coverage"] == pytest.approx(0.68310416, abs=1e-6)
    assert full["catboost"] == pytest.approx(0.72537245, abs=1e-6)

    counts = experiment["comparison"]["10"]
    assert counts["improved"] == 37
    assert counts["unchanged"] == 34
    assert counts["degraded"] == 25
