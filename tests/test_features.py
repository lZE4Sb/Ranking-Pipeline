"""Проверки признаков пары запрос-название и coverage-baseline."""

import json
from pathlib import Path

import polars as pl
import pytest

from main import load_config, prepare_dataset
from src.baselines import make_baseline
from src.features import FEATURE_COLUMNS, build_features, tokenize
from src.metrics import evaluate_protocol


def _frames():
    requests = pl.DataFrame(
        {
            "request_id": ["q1", "q2", "q3"],
            "query_text": ["red red shoes", "!!!", "Red, SHOES-2!"],
            "query_class": ["ignored-1", "ignored-2", "ignored-3"],
        }
    )
    catalog = pl.DataFrame(
        {
            "item_id": ["i1", "i2", "i3"],
            "title": ["red jacket hat", "blue shoes", "red shoes 2"],
            "product_class": ["ignored"] * 3,
        }
    )
    keys = pl.DataFrame({"request_id": ["q1", "q1", "q2", "q3"], "item_id": ["i1", "i2", "i3", "i3"]})
    return keys, requests, catalog


def test_tokenization_lower_unique_and_empty():
    assert tokenize("Red, RED shoes-2!") == frozenset({"red", "shoes", "2"})
    assert tokenize("red red shoes") == frozenset({"red", "shoes"})
    assert tokenize("!!! --- ...") == frozenset()


def test_feature_formulas_repeated_words_and_empty_tokens():
    keys, requests, catalog = _frames()
    out = build_features(keys, requests, catalog)
    assert out.columns == ["request_id", "item_id", *FEATURE_COLUMNS]
    assert out.height == keys.height
    assert out.select(["request_id", "item_id"]).n_unique() == keys.height
    by_key = {(row["request_id"], row["item_id"]): row for row in out.to_dicts()}

    # q1: {"red","shoes"} vs i1: {"red","jacket","hat"}
    row = by_key[("q1", "i1")]
    assert row["overlap"] == pytest.approx(1.0)
    assert row["query_coverage"] == pytest.approx(0.5)
    assert row["title_coverage"] == pytest.approx(1.0 / 3)
    assert row["jaccard"] == pytest.approx(0.25)
    assert row["n_query"] == pytest.approx(2.0)
    assert row["n_title"] == pytest.approx(3.0)

    # пустой после токенизации запрос: знаменатели >= 1
    empty_row = by_key[("q2", "i3")]
    assert empty_row["overlap"] == 0
    assert empty_row["query_coverage"] == 0
    assert empty_row["title_coverage"] == 0
    assert empty_row["jaccard"] == 0
    assert empty_row["n_query"] == 0
    assert empty_row["n_title"] == 3

    # регистр и пунктуация
    assert by_key[("q3", "i3")]["overlap"] == 3
    assert by_key[("q3", "i3")]["jaccard"] == pytest.approx(1.0)

    for name in FEATURE_COLUMNS:
        assert out.schema[name] == pl.Float32


def test_row_order_and_changed_labels_do_not_change_features():
    keys, requests, catalog = _frames()
    first = build_features(keys, requests, catalog)
    shuffled = build_features(keys.reverse(), requests.reverse(), catalog.reverse())
    assert first.equals(shuffled)

    labeled_a = keys.with_columns(pl.Series("label", [0, 1, 2, 2]))
    labeled_b = keys.with_columns(pl.Series("label", [2, 0, 2, 1]))
    assert build_features(labeled_a, requests, catalog).equals(
        build_features(labeled_b, requests, catalog)
    )


def test_rejects_bad_inputs():
    keys, requests, catalog = _frames()

    with pytest.raises(ValueError, match="unique"):
        build_features(keys.vstack(keys.head(1)), requests, catalog)

    bad_request = keys.with_columns(
        pl.when(pl.col("request_id") == "q1")
        .then(pl.lit("q999"))
        .otherwise(pl.col("request_id"))
        .alias("request_id")
    )
    with pytest.raises(ValueError, match="unknown request_id"):
        build_features(bad_request, requests, catalog)

    bad_item = keys.with_columns(
        pl.when(pl.col("item_id") == "i1")
        .then(pl.lit("i999"))
        .otherwise(pl.col("item_id"))
        .alias("item_id")
    )
    with pytest.raises(ValueError, match="unknown item_id"):
        build_features(bad_item, requests, catalog)

    with pytest.raises(ValueError, match="missing required columns"):
        build_features(keys.drop("item_id"), requests, catalog)


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data" / "wands" / "raw" / "label.csv").exists(),
    reason="Локальные исходники WANDS недоступны",
)
def test_integration_wands_features_sizes_and_coverage_ndcg():
    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root / "reports" / "wands_reference.json").read_text(encoding="utf-8"))
    cfg = load_config("configs/wands.yaml")
    cfg.data.raw_dir = str(root / "data" / "wands" / "raw")
    prepared = prepare_dataset(cfg)
    ds = prepared.dataset

    train_keys = prepared.judgments.filter(pl.col("split") == "train").select(
        ["request_id", "item_id"]
    )
    val_keys = prepared.judgments.filter(pl.col("split") == "validation").select(
        ["request_id", "item_id"]
    )
    assert train_keys.height == 148754
    assert val_keys.height == reference["normal"]["validation"]["pairs"]

    train_features = build_features(train_keys, ds.requests, ds.catalog)
    assert train_features.shape == (148754, 8)
    val_features = build_features(val_keys, ds.requests, ds.catalog)
    assert val_features.shape == (43403, 8)
    assert {name: val_features.schema[name] for name in FEATURE_COLUMNS} == {
        name: pl.Float32 for name in FEATURE_COLUMNS
    }

    predictions = make_baseline(
        "existing", val_features, score_col="query_coverage"
    )
    val_judgments = prepared.judgments.filter(pl.col("split") == "validation")
    val_ids = prepared.request_splits.filter(pl.col("split") == "validation")[
        "request_id"
    ].to_list()
    result = evaluate_protocol(
        "judged_pool",
        val_ids,
        predictions,
        val_judgments,
        k=10,
        min_label=1,
        metrics=["ndcg"],
    )["ndcg"]
    assert result.value == pytest.approx(0.68310416, abs=1e-6)
    assert result.n_scored == 96
