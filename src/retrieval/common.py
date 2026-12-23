"""Общие проверки таблиц кандидатов retrieval (BM25, dense, RRF)."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.data.contracts import ITEM_ID, REQUEST_ID, validate_candidates

CANDIDATE_COLUMNS = [REQUEST_ID, ITEM_ID, "source", "source_score", "source_rank"]
CANDIDATE_SCHEMA = {
    REQUEST_ID: pl.String,
    ITEM_ID: pl.String,
    "source": pl.String,
    "source_score": pl.Float64,
    "source_rank": pl.Int64,
}


def validate_retrieval_candidates(
    candidates: pl.DataFrame,
    requests: pl.DataFrame,
    *,
    k: int,
    catalog: pl.DataFrame | None = None,
    source_name: str = "bm25",
    positive_scores: bool = True,
) -> None:
    if type(k) is not int or k <= 0:
        raise ValueError(f"k must be a positive int, got {k!r}")
    missing = [col for col in CANDIDATE_COLUMNS if col not in candidates.columns]
    if missing:
        raise ValueError(f"candidates: missing required columns {missing}")
    validate_candidates(candidates, requests, catalog)

    if candidates.schema["source"] != pl.String:
        raise TypeError("candidates.source must be String")
    if candidates["source"].null_count() > 0:
        raise ValueError("candidates.source contains nulls")
    if candidates.height and (candidates["source"] != source_name).any():
        raise ValueError(f"candidates.source must be {source_name!r}")

    score_dtype = candidates.schema["source_score"]
    if not score_dtype.is_numeric() or score_dtype == pl.Boolean:
        raise TypeError("candidates.source_score must be numeric")
    if candidates["source_score"].null_count() > 0:
        raise ValueError("candidates.source_score contains nulls")
    scores = candidates["source_score"].cast(pl.Float64).to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("candidates.source_score contains non-finite values")
    if positive_scores and len(scores) and not (scores > 0).all():
        raise ValueError("candidates.source_score must be positive")

    rank_dtype = candidates.schema["source_rank"]
    if not rank_dtype.is_integer():
        raise TypeError("candidates.source_rank must be integer")
    if candidates["source_rank"].null_count() > 0:
        raise ValueError("candidates.source_rank contains nulls")
    if candidates.height and (candidates["source_rank"] < 1).any():
        raise ValueError("candidates.source_rank must start at 1")

    for request_id, group in candidates.group_by(REQUEST_ID):
        n = group.height
        if n > k:
            raise ValueError(
                f"request {request_id[0]!r} has {n} candidates, exceeding k={k}"
            )
        ordered = group.sort("source_rank")
        ranks = ordered["source_rank"].to_list()
        if ranks != list(range(1, n + 1)):
            raise ValueError(
                f"source_rank for request {request_id[0]!r} must be contiguous 1..{n}"
            )
        ordered_scores = ordered["source_score"].to_list()
        ordered_items = ordered[ITEM_ID].to_list()
        for pos in range(1, n):
            prev_s, cur_s = ordered_scores[pos - 1], ordered_scores[pos]
            if prev_s < cur_s:
                raise ValueError("source_rank must be ordered by decreasing source_score")
            if prev_s == cur_s and ordered_items[pos - 1] > ordered_items[pos]:
                raise ValueError(
                    "ties in source_score must be ordered by ascending item_id"
                )
