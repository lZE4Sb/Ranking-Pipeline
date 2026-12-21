"""Contract checks for ranking tables and synthetic fixtures."""

from datetime import datetime

import polars as pl
import pytest

from src.data import (
    filter_history,
    make_history_fixture,
    make_synthetic_dataset,
    make_synthetic_vectors,
    split_labeled_table,
    validate_candidates,
    validate_catalog,
    validate_dataset,
    validate_judgments,
    validate_requests,
    validate_vectors,
)


@pytest.fixture
def ds():
    return make_synthetic_dataset(seed=42)


def _validate(ds, **overrides):
    kwargs = dict(
        allowed_labels=ds.labels.values(),
        catalog=ds.catalog,
        require_query_text=True,
        require_catalog=True,
    )
    kwargs.update(overrides)
    validate_dataset(ds.requests, ds.candidates, ds.judgments, **kwargs)


def test_synthetic_dataset_valid_and_has_edge_cases(ds):
    _validate(ds)

    # request without candidates and a positive judgment outside candidates
    empty_requests = set(ds.requests["request_id"].to_list()) - set(
        ds.candidates["request_id"].to_list()
    )
    assert "r3" in empty_requests
    positives = set(
        ds.judgments.filter(pl.col("label") > 0).select(["request_id", "item_id"]).rows()
    )
    candidate_pairs = set(ds.candidates.select(["request_id", "item_id"]).rows())
    assert ("r3", "i10") in positives - candidate_pairs

    # candidate without judgment
    judgment_pairs = set(ds.judgments.select(["request_id", "item_id"]).rows())
    assert ("r5", "i9") in candidate_pairs - judgment_pairs

    # group with only zero labels
    r4_labels = ds.judgments.filter(pl.col("request_id") == "r4")["label"].to_list()
    assert r4_labels and all(label == 0 for label in r4_labels)

    # repeated search phrase across requests
    phrase_counts = ds.requests.group_by("query_text").len()
    assert phrase_counts.filter(pl.col("len") > 1).height >= 1


def test_duplicate_and_unknown_ids_rejected(ds):
    dup_requests = ds.requests.vstack(ds.requests.head(1))
    with pytest.raises(ValueError, match="unique"):
        validate_requests(dup_requests)

    dup_catalog = ds.catalog.vstack(ds.catalog.head(1))
    with pytest.raises(ValueError, match="unique"):
        validate_catalog(dup_catalog)

    dup_candidates = ds.candidates.vstack(ds.candidates.head(1))
    with pytest.raises(ValueError, match="unique"):
        validate_candidates(dup_candidates, ds.requests, ds.catalog)

    dup_judgments = ds.judgments.vstack(ds.judgments.head(1))
    with pytest.raises(ValueError, match="unique"):
        validate_judgments(dup_judgments, ds.requests, ds.labels.values(), ds.catalog)

    bad_request = ds.candidates.with_columns(
        pl.when(pl.col("request_id") == "r1")
        .then(pl.lit("r999"))
        .otherwise(pl.col("request_id"))
        .alias("request_id")
    )
    with pytest.raises(ValueError, match="unknown request_id"):
        validate_candidates(bad_request, ds.requests, ds.catalog)

    bad_item = ds.candidates.with_columns(
        pl.when(pl.col("item_id") == "i1")
        .then(pl.lit("i999"))
        .otherwise(pl.col("item_id"))
        .alias("item_id")
    )
    with pytest.raises(ValueError, match="unknown item_id"):
        validate_candidates(bad_item, ds.requests, ds.catalog)

    bad_judgment_item = ds.judgments.with_columns(
        pl.when(pl.col("item_id") == "i1")
        .then(pl.lit("i999"))
        .otherwise(pl.col("item_id"))
        .alias("item_id")
    )
    with pytest.raises(ValueError, match="unknown item_id"):
        validate_judgments(bad_judgment_item, ds.requests, ds.labels.values(), ds.catalog)


def test_invalid_labels_nulls_types_and_label_column_rejected(ds):
    bad_labels = ds.judgments.with_columns(
        pl.when(pl.col("item_id") == "i1")
        .then(pl.lit(99))
        .otherwise(pl.col("label"))
        .alias("label")
    )
    with pytest.raises(ValueError, match="invalid values"):
        validate_judgments(bad_labels, ds.requests, ds.labels.values(), ds.catalog)

    with_label = ds.candidates.with_columns(pl.lit(0).alias("label"))
    with pytest.raises(ValueError, match="label"):
        validate_candidates(with_label, ds.requests, ds.catalog)

    wrong_dtype = pl.DataFrame({"request_id": [1, 2], "item_id": ["i1", "i2"]})
    with pytest.raises(TypeError, match="String"):
        validate_candidates(wrong_dtype, ds.requests, ds.catalog)

    null_item = ds.candidates.with_columns(
        pl.Series("item_id", [None] + ds.candidates["item_id"].to_list()[1:], dtype=pl.String)
    )
    with pytest.raises(ValueError, match="null"):
        validate_candidates(null_item, ds.requests, ds.catalog)

    with pytest.raises(ValueError, match="empty"):
        validate_requests(pl.DataFrame({"request_id": [""], "query_text": ["q"]}))


def test_provided_candidates_without_catalog(ds):
    requests = pl.DataFrame({"request_id": ["r1", "r2"]})
    candidates = ds.candidates.filter(pl.col("request_id").is_in(["r1", "r2"]))
    judgments = ds.judgments.filter(pl.col("request_id").is_in(["r1", "r2"]))
    validate_dataset(
        requests,
        candidates,
        judgments,
        allowed_labels=ds.labels.values(),
        catalog=None,
    )
    with pytest.raises(ValueError, match="catalog is required"):
        validate_dataset(
            requests,
            candidates,
            judgments,
            allowed_labels=ds.labels.values(),
            catalog=None,
            require_catalog=True,
        )


def test_split_labeled_table_preserves_keys_and_features():
    labeled = pl.DataFrame(
        {
            "request_id": ["r1", "r1", "r2", "r3"],
            "item_id": ["i1", "i2", "i1", "i3"],
            "score": [0.1, 0.2, 0.3, 0.4],
            "label": [0, 2, 1, 0],
        }
    )
    candidates, judgments = split_labeled_table(labeled)
    assert candidates.columns == ["request_id", "item_id", "score"]
    assert judgments.columns == ["request_id", "item_id", "label"]
    assert candidates.select(["request_id", "item_id"]).equals(
        labeled.select(["request_id", "item_id"])
    )
    assert judgments.select(["request_id", "item_id"]).equals(
        labeled.select(["request_id", "item_id"])
    )

    candidates, judgments = split_labeled_table(labeled, feature_cols=["score"])
    assert candidates.columns == ["request_id", "item_id", "score"]


def test_vectors_validation():
    vectors = make_synthetic_vectors(seed=42)
    validate_vectors(vectors, id_column="item_id", dim=4)

    with pytest.raises(ValueError, match="dimension"):
        validate_vectors(vectors, id_column="item_id", dim=3)

    wrong_len = pl.DataFrame(
        {
            "item_id": ["i1", "i2"],
            "vector": [[1.0, 2.0], [3.0]],
        }
    )
    with pytest.raises(ValueError, match="dimension"):
        validate_vectors(wrong_len, id_column="item_id")

    non_finite = pl.DataFrame(
        {
            "item_id": ["i1", "i2"],
            "vector": [[float("nan"), 1.0], [2.0, 3.0]],
        }
    )
    with pytest.raises(ValueError, match="non-finite"):
        validate_vectors(non_finite, id_column="item_id")


def test_history_filter_excludes_cutoff_and_future():
    events, as_of = make_history_fixture()
    filtered = filter_history(events, as_of)
    assert filtered.height == 1
    assert filtered["item_id"].to_list() == ["i1"]
    assert filtered["ts"].max() < as_of


def test_history_filter_accepts_integer_timestamps():
    events = pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1"],
            "item_id": ["i1", "i2", "i3"],
            "event_type": ["view", "view", "buy"],
            "ts": [5, 10, 15],
        }
    )
    filtered = filter_history(events, 10)
    assert filtered["item_id"].to_list() == ["i1"]
