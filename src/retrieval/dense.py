"""Точный dense-поиск: L2-нормировка, FAISS IndexFlatIP и детерминированный top-K."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from src.data.contracts import ITEM_ID, REQUEST_ID, validate_vectors
from src.retrieval.common import (
    CANDIDATE_COLUMNS,
    CANDIDATE_SCHEMA,
    validate_retrieval_candidates,
)

SOURCE_NAME = "dense"


@dataclass(frozen=True)
class DenseIndex:
    faiss_index: object
    item_ids: tuple[str, ...]
    item_positions: dict[str, int]
    dim: int


def _import_faiss():
    try:
        import faiss
    except ImportError as exc:
        raise ImportError(
            "faiss-cpu is required for dense retrieval; install with "
            "`python -m pip install faiss-cpu==1.16.1`"
        ) from exc
    return faiss


def _l2_normalize(matrix: np.ndarray, *, label: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{label}: vectors must be a 2-D matrix")
    if arr.shape[1] <= 0:
        raise ValueError(f"{label}: vector dimension must be positive")
    if arr.shape[0] and not np.isfinite(arr).all():
        raise ValueError(f"{label}: vectors contain non-finite values after Float32")
    norms = np.linalg.norm(arr, axis=1)
    if arr.shape[0] and (not np.isfinite(norms).all() or (norms <= 0).any()):
        raise ValueError(f"{label}: vectors must have positive finite norms")
    normalized = arr / norms[:, None] if arr.shape[0] else arr
    if arr.shape[0] and not np.isfinite(normalized).all():
        raise ValueError(f"{label}: normalized vectors contain non-finite values")
    return np.ascontiguousarray(normalized.astype(np.float32))


def _matrix_from_frame(frame: pl.DataFrame, *, label: str) -> np.ndarray:
    if frame.height == 0:
        raise ValueError(f"{label}: vector table must not be empty")
    rows = frame["vector"].to_list()
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(rows, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: vectors must be numeric lists") from exc


def validate_vector_frame(
    frame: pl.DataFrame,
    *,
    id_column: str,
    expected_ids,
    dim: int | None = None,
    label: str = "vectors",
) -> tuple[tuple[str, ...], np.ndarray, int]:
    """Проверить таблицу id/vector и вернуть IDs (sorted), L2-нормированные Float32, dim."""
    missing = [c for c in (id_column, "vector") if c not in frame.columns]
    if missing:
        raise ValueError(f"{label}: missing required columns {missing}")
    validate_vectors(frame, id_column=id_column, dim=dim)
    if expected_ids is not None:
        expected_set = set(expected_ids)
        actual_set = set(frame[id_column].to_list())
        if actual_set != expected_set:
            missing_ids = sorted(expected_set - actual_set)[:5]
            extra_ids = sorted(actual_set - expected_set)[:5]
            raise ValueError(
                f"{label}: ID set mismatch with expected slice: "
                f"missing={missing_ids}, extra={extra_ids}"
            )
    ordered = frame.select([id_column, "vector"]).sort(id_column)
    matrix = _matrix_from_frame(ordered, label=label)
    if matrix.shape[1] <= 0:
        raise ValueError(f"{label}: vector dimension must be positive")
    if dim is not None and matrix.shape[1] != dim:
        raise ValueError(
            f"{label}: vector dimension {matrix.shape[1]} does not match {dim}"
        )
    normalized = _l2_normalize(matrix, label=label)
    return tuple(ordered[id_column].to_list()), normalized, int(normalized.shape[1])


def read_vector_parquet(
    path: str | Path,
    *,
    id_column: str,
    expected_ids,
    dim: int | None = None,
) -> tuple[tuple[str, ...], np.ndarray, int]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"vector parquet not found: {path}")
    frame = pl.read_parquet(path)
    return validate_vector_frame(
        frame,
        id_column=id_column,
        expected_ids=expected_ids,
        dim=dim,
        label=path.name,
    )


def build_index(
    item_vectors: pl.DataFrame,
    catalog: pl.DataFrame,
    *,
    dim: int | None = None,
) -> DenseIndex:
    """Построить точный FAISS IndexFlatIP по каталогу и векторам товаров."""
    for col in (ITEM_ID,):
        if col not in catalog.columns:
            raise ValueError(f"catalog: missing required column '{col}'")
    if catalog.schema[ITEM_ID] != pl.String:
        raise TypeError("catalog.item_id must be String")
    if catalog[ITEM_ID].null_count() > 0 or catalog[ITEM_ID].n_unique() != catalog.height:
        raise ValueError("catalog.item_id must be unique and non-null")
    expected_ids = [str(x) for x in catalog[ITEM_ID].to_list()]
    item_ids, normalized, vector_dim = validate_vector_frame(
        item_vectors,
        id_column=ITEM_ID,
        expected_ids=expected_ids,
        dim=dim,
        label="item_vectors",
    )
    faiss = _import_faiss()
    index = faiss.IndexFlatIP(vector_dim)
    index.add(normalized)
    positions = {item_id: pos for pos, item_id in enumerate(item_ids)}
    return DenseIndex(
        faiss_index=index,
        item_ids=item_ids,
        item_positions=positions,
        dim=vector_dim,
    )


def _request_ids(requests) -> list[str]:
    if isinstance(requests, pl.DataFrame):
        if REQUEST_ID not in requests.columns:
            raise ValueError("requests: missing required column 'request_id'")
        ids = requests[REQUEST_ID].to_list()
    else:
        ids = list(requests)
    if any(not isinstance(rid, str) or not rid for rid in ids):
        raise ValueError("request ids must be non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("request ids must be unique")
    return sorted(ids)


def _search_query_row(
    index: DenseIndex, query: np.ndarray, k: int
) -> list[tuple[float, str]]:
    n_items = len(index.item_ids)
    if n_items == 0:
        return []
    if k >= n_items:
        search_k = n_items
    else:
        search_k = min(k + 1, n_items)
    scores, inds = index.faiss_index.search(query.reshape(1, -1), search_k)
    scores = scores[0]
    inds = inds[0]
    if k < n_items:
        boundary = float(scores[k - 1])
        while search_k < n_items and float(scores[-1]) >= boundary:
            search_k = min(n_items, max(search_k * 2, search_k + 1))
            scores, inds = index.faiss_index.search(query.reshape(1, -1), search_k)
            scores = scores[0]
            inds = inds[0]
    pairs = [
        (float(scores[pos]), index.item_ids[int(inds[pos])])
        for pos in range(len(inds))
        if int(inds[pos]) >= 0
    ]
    pairs.sort(key=lambda item: (-item[0], item[1]))
    return pairs[:k]


def retrieve(
    index: DenseIndex,
    query_vectors: pl.DataFrame,
    requests,
    k: int = 100,
    *,
    per_request_sec: list[float] | None = None,
) -> pl.DataFrame:
    """Вернуть top-K dense-кандидатов (cosine, source=dense).

    Если передан ``per_request_sec``, дополнительно измеряется задержка
    одиночного поиска после одного прогревочного запроса.
    """
    if type(k) is not int or k <= 0:
        raise ValueError(f"k must be a positive int, got {k!r}")
    ids = _request_ids(requests)
    query_ids, normalized_queries, dim = validate_vector_frame(
        query_vectors,
        id_column=REQUEST_ID,
        expected_ids=ids,
        dim=index.dim,
        label="query_vectors",
    )
    if dim != index.dim:
        raise ValueError("query and item vector dimensions differ")
    request_frame = pl.DataFrame(
        {REQUEST_ID: ids}, schema={REQUEST_ID: pl.String}
    )
    rows = {col: [] for col in CANDIDATE_COLUMNS}
    if per_request_sec is not None and query_ids:
        _search_query_row(index, normalized_queries[0], k)
    for pos, request_id in enumerate(query_ids):
        t0 = time.perf_counter()
        hits = _search_query_row(index, normalized_queries[pos], k)
        if per_request_sec is not None:
            per_request_sec.append(time.perf_counter() - t0)
        for rank, (score, item_id) in enumerate(hits, start=1):
            rows[REQUEST_ID].append(request_id)
            rows[ITEM_ID].append(item_id)
            rows["source"].append(SOURCE_NAME)
            rows["source_score"].append(score)
            rows["source_rank"].append(rank)
    candidates = pl.DataFrame(rows, schema=CANDIDATE_SCHEMA).sort(
        [REQUEST_ID, "source_rank"]
    )
    validate_retrieval_candidates(
        candidates,
        request_frame,
        k=k,
        catalog=pl.DataFrame(
            {ITEM_ID: list(index.item_ids)}, schema={ITEM_ID: pl.String}
        ),
        source_name=SOURCE_NAME,
        positive_scores=False,
    )
    return candidates
