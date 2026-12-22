"""Проверки детерминированного BM25-поиска по названиям."""

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from src.retrieval.bm25 import (
    CANDIDATE_COLUMNS,
    build_index,
    retrieve,
    score_pairs,
    validate_retrieval_candidates,
)


def _cfg():
    return OmegaConf.create(
        {"name": "bm25", "method": "lucene", "k1": 1.5, "b": 0.75, "k": 100}
    )


def _catalog():
    return pl.DataFrame(
        {
            "item_id": ["a", "b", "c", "d", "e"],
            "title": [
                "red shoes",
                "red shoes",
                "blue hat",
                "red red hat",
                "green shoes",
            ],
        }
    )


def _requests():
    return pl.DataFrame(
        {
            "request_id": ["q1", "q2", "q3", "q4"],
            "query_text": ["red shoes", "blue", "unknownword", "!!!"],
        }
    )


def test_retrieve_batch_single_ties_and_limits():
    catalog = _catalog()
    cfg = _cfg()
    index = build_index(catalog, cfg)
    assert index.item_ids == ("a", "b", "c", "d", "e")

    requests = _requests()
    batch = retrieve(index, requests, k=2)
    assert batch.columns == CANDIDATE_COLUMNS
    assert set(batch["source"].unique().to_list()) == {"bm25"}
    assert set(batch["request_id"].unique().to_list()) == {"q1", "q2"}
    q1 = batch.filter(pl.col("request_id") == "q1").sort("source_rank")
    assert q1["item_id"].to_list() == ["a", "b"]  # ничья: меньший item_id выше
    assert q1["source_rank"].to_list() == [1, 2]
    assert q1["source_score"].is_finite().all()

    single = pl.concat(
        [
            retrieve(index, requests.filter(pl.col("request_id") == rid), k=2)
            for rid in sorted(requests["request_id"].to_list())
        ],
        how="vertical",
    ).sort(["request_id", "source_rank"])
    assert batch.sort(["request_id", "source_rank"]).equals(single)

    unknown = retrieve(index, requests.filter(pl.col("request_id") == "q3"), k=5)
    empty_tokens = retrieve(index, requests.filter(pl.col("request_id") == "q4"), k=5)
    for frame in (unknown, empty_tokens):
        assert frame.height == 0
        assert frame.columns == CANDIDATE_COLUMNS
        assert frame.schema["source_rank"] == pl.Int64

    big_k = retrieve(index, requests.filter(pl.col("request_id") == "q1"), k=99)
    assert big_k.height <= catalog.height
    assert big_k["source_rank"].to_list() == list(range(1, big_k.height + 1))


def test_catalog_row_order_does_not_change_index_or_results():
    catalog = _catalog()
    first_index = build_index(catalog, _cfg())
    second_index = build_index(catalog.reverse(), _cfg())
    requests = _requests()
    first = retrieve(first_index, requests, k=5)
    second = retrieve(second_index, requests, k=5)
    assert first.equals(second)


def test_allowed_filter_fills_vacated_slots():
    catalog = _catalog()
    index = build_index(catalog, _cfg())
    request = pl.DataFrame({"request_id": ["q1"], "query_text": ["red shoes"]})

    all_positive = retrieve(index, request, k=99)
    top_one = retrieve(index, request, k=1)["item_id"][0]
    remaining = sorted(set(all_positive["item_id"].to_list()) - {top_one})
    filtered = retrieve(index, request, k=1, allowed_item_ids=remaining)
    assert filtered.height == 1
    assert filtered["item_id"][0] in remaining
    assert filtered["item_id"][0] != top_one
    assert filtered["source_rank"][0] == 1

    empty_allowed = retrieve(index, request, k=5, allowed_item_ids=[])
    assert empty_allowed.height == 0
    assert empty_allowed.columns == CANDIDATE_COLUMNS

    none_matching = retrieve(index, request, k=5, allowed_item_ids=["c"])
    assert none_matching.height == 0

    with pytest.raises(TypeError):
        retrieve(index, request, k=5, allowed_item_ids=[1])


def test_score_pairs_includes_zeros_and_matches_retrieve():
    catalog = _catalog()
    index = build_index(catalog, _cfg())
    requests = _requests()
    keys = pl.DataFrame(
        {
            "request_id": ["q1"] * 5 + ["q2"],
            "item_id": ["a", "b", "c", "d", "e", "c"],
        }
    )
    scores = score_pairs(index, requests, keys)
    assert scores.columns == ["request_id", "item_id", "score"]
    assert scores.height == keys.height
    by_key = {(r["request_id"], r["item_id"]): r["score"] for r in scores.to_dicts()}
    assert by_key[("q1", "c")] == 0.0  # blue hat не содержит red/shoes
    assert by_key[("q2", "c")] > 0

    retrieved = retrieve(index, requests, k=99)
    for row in retrieved.to_dicts():
        assert by_key[(row["request_id"], row["item_id"])] == pytest.approx(
            row["source_score"], abs=1e-12
        )

    with pytest.raises(ValueError, match="label"):
        score_pairs(index, requests, keys.with_columns(pl.lit(0).alias("label")))
    with pytest.raises(ValueError, match="unknown item_id"):
        score_pairs(
            index,
            requests,
            pl.DataFrame({"request_id": ["q1"], "item_id": ["zzz"]}),
        )
    with pytest.raises(ValueError, match="unknown request_id"):
        score_pairs(
            index,
            requests,
            pl.DataFrame({"request_id": ["q999"], "item_id": ["a"]}),
        )
    with pytest.raises(ValueError, match="unique"):
        score_pairs(
            index,
            requests,
            pl.DataFrame({"request_id": ["q1", "q1"], "item_id": ["a", "a"]}),
        )


def test_repeated_document_terms_affect_tf():
    cfg = _cfg()
    index = build_index(
        pl.DataFrame({"item_id": ["a", "b"], "title": ["red", "red red"]}), cfg
    )
    requests = pl.DataFrame({"request_id": ["q"], "query_text": ["red red"]})
    keys = pl.DataFrame({"request_id": ["q", "q"], "item_id": ["a", "b"]})
    scores = {
        row["item_id"]: row["score"]
        for row in score_pairs(index, requests, keys).to_dicts()
    }
    assert scores["b"] > scores["a"] > 0


def test_validate_retrieval_candidates_rejects_bad_frames():
    catalog = _catalog()
    index = build_index(catalog, _cfg())
    request = pl.DataFrame({"request_id": ["q1"], "query_text": ["red shoes"]})
    good = retrieve(index, request, k=10)
    validate_retrieval_candidates(good, request, k=10, catalog=catalog)

    bad_source = good.with_columns(pl.lit("other").alias("source"))
    with pytest.raises(ValueError, match="source"):
        validate_retrieval_candidates(bad_source, request, k=10, catalog=catalog)

    bad_rank = good.with_columns(
        pl.when(pl.col("source_rank") == 2)
        .then(pl.lit(3))
        .otherwise(pl.col("source_rank"))
        .alias("source_rank")
    )
    with pytest.raises(ValueError, match="contiguous"):
        validate_retrieval_candidates(bad_rank, request, k=10, catalog=catalog)

    over_limit = good.head(2)
    with pytest.raises(ValueError, match="exceeding k"):
        validate_retrieval_candidates(over_limit, request, k=1, catalog=catalog)

    bad_score = good.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(float("nan"))
        .otherwise(pl.col("source_score"))
        .alias("source_score")
    )
    with pytest.raises(ValueError, match="non-finite"):
        validate_retrieval_candidates(bad_score, request, k=10, catalog=catalog)

    nonpositive = good.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(0.0)
        .otherwise(pl.col("source_score"))
        .alias("source_score")
    )
    with pytest.raises(ValueError, match="positive"):
        validate_retrieval_candidates(nonpositive, request, k=10, catalog=catalog)

    wrong_tie_order = pl.DataFrame(
        {
            "request_id": ["q1", "q1"],
            "item_id": ["b", "a"],
            "source": ["bm25", "bm25"],
            "source_score": [1.0, 1.0],
            "source_rank": [1, 2],
        }
    )
    with pytest.raises(ValueError, match="ascending item_id"):
        validate_retrieval_candidates(
            wrong_tie_order, request, k=10, catalog=catalog
        )
