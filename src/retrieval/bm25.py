"""Детерминированный BM25-поиск по названиям товаров (bm25s)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import polars as pl

from src.data.contracts import (
    ITEM_ID,
    LABEL,
    REQUEST_ID,
    validate_candidates,
)
from src.features import TOKENIZATION_SCHEME, tokenize_sequence

SOURCE_NAME = "bm25"
CANDIDATE_COLUMNS = [REQUEST_ID, ITEM_ID, "source", "source_score", "source_rank"]
CANDIDATE_SCHEMA = {
    REQUEST_ID: pl.String,
    ITEM_ID: pl.String,
    "source": pl.String,
    "source_score": pl.Float64,
    "source_rank": pl.Int64,
}


@dataclass(frozen=True)
class BM25Index:
    retriever: object
    item_ids: tuple[str, ...]
    item_positions: dict[str, int]
    catalog: pl.DataFrame
    method: str
    k1: float
    b: float
    catalog_sha256: str
    tokenization_scheme: str = TOKENIZATION_SCHEME


def catalog_sha256(catalog: pl.DataFrame) -> str:
    ordered = catalog.select([ITEM_ID, "title"]).sort(ITEM_ID)
    lines = [f"{iid}\t{title}" for iid, title in ordered.iter_rows()]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _import_bm25s():
    try:
        import bm25s
    except ImportError as exc:
        raise ImportError(
            "bm25s==0.3.17 is required for retrieval; install with "
            "`python -m pip install bm25s==0.3.17`"
        ) from exc
    return bm25s


def _retrieval_params(cfg_retrieval) -> tuple[str, str, float, float]:
    name = str(cfg_retrieval.get("name", "bm25"))
    if name != "bm25":
        raise ValueError(f"retrieval.name must be 'bm25', got {name!r}")
    method = str(cfg_retrieval.get("method", "lucene"))
    if method != "lucene":
        raise ValueError(f"retrieval.method must be 'lucene', got {method!r}")
    k1 = float(cfg_retrieval.get("k1", 1.5))
    b = float(cfg_retrieval.get("b", 0.75))
    if not np.isfinite(k1) or k1 < 0:
        raise ValueError(f"retrieval.k1 must be finite and >= 0, got {k1}")
    if not np.isfinite(b) or not 0 <= b <= 1:
        raise ValueError(f"retrieval.b must be finite in [0, 1], got {b}")
    return name, method, k1, b


def _validate_catalog(catalog: pl.DataFrame) -> pl.DataFrame:
    missing = [col for col in (ITEM_ID, "title") if col not in catalog.columns]
    if missing:
        raise ValueError(f"catalog: missing required columns {missing}")
    for col in (ITEM_ID, "title"):
        if catalog.schema[col] != pl.String:
            raise TypeError(f"catalog.{col} must be String, got {catalog.schema[col]}")
        if catalog[col].null_count() > 0:
            raise ValueError(f"catalog.{col} contains nulls")
    if catalog[ITEM_ID].n_unique() != catalog.height:
        raise ValueError("catalog.item_id must be unique")
    if catalog.height == 0:
        raise ValueError("catalog must not be empty")
    return catalog.select([ITEM_ID, "title"]).sort(ITEM_ID)


def _validate_retrieval_requests(requests: pl.DataFrame) -> None:
    missing = [col for col in (REQUEST_ID, "query_text") if col not in requests.columns]
    if missing:
        raise ValueError(f"requests: missing required columns {missing}")
    for col in (REQUEST_ID, "query_text"):
        if requests.schema[col] != pl.String:
            raise TypeError(f"requests.{col} must be String, got {requests.schema[col]}")
    if requests[REQUEST_ID].null_count() > 0:
        raise ValueError("requests.request_id contains nulls")
    if (requests[REQUEST_ID].str.strip_chars() == "").any():
        raise ValueError("requests.request_id contains empty values")
    if requests["query_text"].null_count() > 0:
        raise ValueError("requests.query_text contains nulls")
    if requests[REQUEST_ID].n_unique() != requests.height:
        raise ValueError("requests.request_id must be unique")


def build_index(catalog: pl.DataFrame, cfg_retrieval) -> BM25Index:
    """Построить BM25-индекс по полному каталогу (item_id, title)."""
    _name, method, k1, b = _retrieval_params(cfg_retrieval)
    ordered = _validate_catalog(catalog)
    item_ids = tuple(ordered[ITEM_ID].to_list())
    corpus = [tokenize_sequence(title) for title in ordered["title"].to_list()]
    bm25s = _import_bm25s()
    retriever = bm25s.BM25(method=method, backend="numpy", k1=k1, b=b)
    retriever.index(corpus, show_progress=False)
    positions = {item_id: pos for pos, item_id in enumerate(item_ids)}
    return BM25Index(
        retriever=retriever,
        item_ids=item_ids,
        item_positions=positions,
        catalog=ordered.select([ITEM_ID]),
        method=method,
        k1=k1,
        b=b,
        catalog_sha256=catalog_sha256(ordered),
    )


def validate_retrieval_candidates(
    candidates: pl.DataFrame,
    requests: pl.DataFrame,
    *,
    k: int,
    catalog: pl.DataFrame | None = None,
    source_name: str = SOURCE_NAME,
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
    if len(scores) and not (scores > 0).all():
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


def _empty_candidates() -> pl.DataFrame:
    return pl.DataFrame(schema=CANDIDATE_SCHEMA)


def retrieve(
    index: BM25Index,
    requests: pl.DataFrame,
    k: int = 100,
    *,
    allowed_item_ids=None,
) -> pl.DataFrame:
    """Вернуть top-K положительных BM25-совпадений по каждому запросу."""
    if type(k) is not int or k <= 0:
        raise ValueError(f"k must be a positive int, got {k!r}")
    _validate_retrieval_requests(requests)
    if allowed_item_ids is not None:
        allowed_list = list(allowed_item_ids)
        if any(not isinstance(item_id, str) for item_id in allowed_list):
            raise TypeError("allowed_item_ids must contain strings")
        allowed_set = set(allowed_list)
        allowed_positions = [
            pos for pos, item_id in enumerate(index.item_ids) if item_id in allowed_set
        ]
    else:
        allowed_positions = None

    if allowed_positions is not None and not allowed_positions:
        return _empty_candidates()

    rows = {col: [] for col in CANDIDATE_COLUMNS}
    for request_id, query_text in requests.select(
        [REQUEST_ID, "query_text"]
    ).iter_rows():
        query_tokens = sorted(set(tokenize_sequence(query_text)))
        if not query_tokens:
            continue
        scores = np.asarray(index.retriever.get_scores(query_tokens), dtype=np.float64)
        if scores.shape != (len(index.item_ids),):
            raise ValueError("BM25 index returned unexpected score vector length")
        if allowed_positions is None:
            positive = np.flatnonzero(scores > 0)
        else:
            mask = np.zeros(len(scores), dtype=bool)
            mask[allowed_positions] = scores[allowed_positions] > 0
            positive = np.flatnonzero(mask)
        if positive.size == 0:
            continue
        # index.item_ids отсортированы, поэтому индекс == строковый порядок item_id
        order = sorted(
            positive.tolist(), key=lambda pos: (-float(scores[pos]), pos)
        )[:k]
        for rank, pos in enumerate(order, start=1):
            rows[REQUEST_ID].append(request_id)
            rows[ITEM_ID].append(index.item_ids[pos])
            rows["source"].append(SOURCE_NAME)
            rows["source_score"].append(float(scores[pos]))
            rows["source_rank"].append(rank)

    candidates = pl.DataFrame(
        rows,
        schema=CANDIDATE_SCHEMA,
    ).sort([REQUEST_ID, "source_rank"])
    validate_retrieval_candidates(
        candidates, requests, k=k, catalog=index.catalog
    )
    return candidates


def score_pairs(
    index: BM25Index,
    requests: pl.DataFrame,
    keys: pl.DataFrame,
) -> pl.DataFrame:
    """Вернуть BM25 score для всех переданных пар ключей, включая нули."""
    _validate_retrieval_requests(requests)
    missing = [col for col in (REQUEST_ID, ITEM_ID) if col not in keys.columns]
    if missing:
        raise ValueError(f"keys: missing required columns {missing}")
    if LABEL in keys.columns:
        raise ValueError("keys must not contain a label column")
    for col in (REQUEST_ID, ITEM_ID):
        if keys.schema[col] != pl.String:
            raise TypeError(f"keys.{col} must be String, got {keys.schema[col]}")
        if keys[col].null_count() > 0:
            raise ValueError(f"keys.{col} contains nulls")
    if keys.select([REQUEST_ID, ITEM_ID]).n_unique() != keys.height:
        raise ValueError("keys must have unique (request_id, item_id) pairs")

    known_requests = set(requests[REQUEST_ID].to_list())
    bad_requests = keys.filter(~pl.col(REQUEST_ID).is_in(known_requests))
    if bad_requests.height:
        raise ValueError(
            f"keys contain unknown request_id: {bad_requests.head(3).to_dicts()}"
        )
    bad_items = keys.filter(~pl.col(ITEM_ID).is_in(index.item_positions.keys()))
    if bad_items.height:
        raise ValueError(f"keys contain unknown item_id: {bad_items.head(3).to_dicts()}")

    query_by_request = {
        rid: text
        for rid, text in requests.select([REQUEST_ID, "query_text"]).iter_rows()
    }
    keys_by_request: dict[str, list[str]] = {}
    for request_id, item_id in keys.select([REQUEST_ID, ITEM_ID]).iter_rows():
        keys_by_request.setdefault(request_id, []).append(item_id)

    rows = []
    for request_id in sorted(keys_by_request):
        query_tokens = sorted(set(tokenize_sequence(query_by_request[request_id])))
        if query_tokens:
            score_vector = np.asarray(
                index.retriever.get_scores(query_tokens), dtype=np.float64
            )
        else:
            score_vector = None
        for item_id in keys_by_request[request_id]:
            score = (
                0.0
                if score_vector is None
                else float(score_vector[index.item_positions[item_id]])
            )
            rows.append((request_id, item_id, score))

    return pl.DataFrame(
        rows,
        schema={REQUEST_ID: pl.String, ITEM_ID: pl.String, "score": pl.Float64},
        orient="row",
    ).sort([REQUEST_ID, ITEM_ID])
