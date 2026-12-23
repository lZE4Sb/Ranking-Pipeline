"""Reciprocal Rank Fusion (RRF) для готовых таблиц BM25 и dense."""

from __future__ import annotations

import math

import polars as pl

from src.data.contracts import ITEM_ID, REQUEST_ID
from src.retrieval.common import (
    CANDIDATE_COLUMNS,
    CANDIDATE_SCHEMA,
    validate_retrieval_candidates,
)

SOURCE_BM25 = "bm25"
SOURCE_DENSE = "dense"
SOURCE_RRF = "rrf"
RRF_CONSTANT = 60.0
RRF_TOP_K = 100

FUSED_SCHEMA = {
    REQUEST_ID: pl.String,
    ITEM_ID: pl.String,
    "source": pl.String,
    "source_score": pl.Float64,
    "source_rank": pl.Int64,
    "bm25_rank": pl.Int64,
    "bm25_score": pl.Float64,
    "dense_rank": pl.Int64,
    "dense_score": pl.Float64,
    "has_bm25": pl.Boolean,
    "has_dense": pl.Boolean,
    "in_top_100": pl.Boolean,
}
FUSED_COLUMNS = list(FUSED_SCHEMA)


def truncate_candidates(frame: pl.DataFrame, rank_limit: int) -> pl.DataFrame:
    if type(rank_limit) is not int or rank_limit <= 0:
        raise ValueError(f"rank_limit must be a positive int, got {rank_limit!r}")
    return frame.filter(pl.col("source_rank") <= rank_limit).select(CANDIDATE_COLUMNS)


def _validate_source(
    frame: pl.DataFrame,
    name: str,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    *,
    source_limit: int,
) -> None:
    if frame.height == 0:
        missing = [c for c in CANDIDATE_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"{name}: missing required columns {missing}")
        if frame.schema["source"] != pl.String:
            raise TypeError(f"{name}.source must be String")
        return
    validate_retrieval_candidates(
        frame,
        requests,
        k=source_limit,
        catalog=catalog,
        source_name=name,
        positive_scores=(name == SOURCE_BM25),
    )


def fuse_rrf(
    bm25: pl.DataFrame,
    dense: pl.DataFrame,
    *,
    limit: int = RRF_TOP_K,
    constant: float = RRF_CONSTANT,
    source_limit: int = RRF_TOP_K,
) -> pl.DataFrame:
    """Полное объединение пар и RRF-ранжирование (равные веса, константа 60).

    Возвращает все пары объединения с исходными рангами/баллами (null, если
    источник отсутствует), итоговым rrf_score/rrf_rank и флагом in_top_100.
    """
    if type(limit) is not int or limit <= 0:
        raise ValueError(f"limit must be a positive int, got {limit!r}")
    if not math.isfinite(constant) or constant < 0:
        raise ValueError(f"constant must be finite and >= 0, got {constant}")
    if type(source_limit) is not int or source_limit <= 0:
        raise ValueError(f"source_limit must be a positive int, got {source_limit}")

    frames = [bm25, dense]
    request_sets = set()
    item_sets = set()
    for frame in frames:
        missing = [c for c in CANDIDATE_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"fusion source: missing required columns {missing}")
        request_sets.update(frame[REQUEST_ID].to_list())
        item_sets.update(frame[ITEM_ID].to_list())
    if not request_sets:
        return pl.DataFrame(schema=FUSED_SCHEMA)
    requests = pl.DataFrame(
        {REQUEST_ID: sorted(request_sets)}, schema={REQUEST_ID: pl.String}
    )
    catalog = pl.DataFrame(
        {ITEM_ID: sorted(item_sets)}, schema={ITEM_ID: pl.String}
    )
    _validate_source(bm25, SOURCE_BM25, requests, catalog, source_limit=source_limit)
    _validate_source(dense, SOURCE_DENSE, requests, catalog, source_limit=source_limit)

    def _index(frame: pl.DataFrame) -> dict[str, dict[str, tuple[int, float]]]:
        result: dict[str, dict[str, tuple[int, float]]] = {
            rid: {} for rid in requests[REQUEST_ID].to_list()
        }
        for rid, iid, rank, score in frame.select(
            [REQUEST_ID, ITEM_ID, "source_rank", "source_score"]
        ).iter_rows():
            result.setdefault(rid, {})[iid] = (int(rank), float(score))
        return result

    bm25_map = _index(bm25)
    dense_map = _index(dense)
    rows = []
    for rid in sorted(request_sets):
        bm = bm25_map.get(rid, {})
        dn = dense_map.get(rid, {})
        item_ids = sorted(set(bm) | set(dn))
        scored = []
        for iid in item_ids:
            bm_hit = bm.get(iid)
            dn_hit = dn.get(iid)
            score = 0.0
            if bm_hit is not None:
                score += 1.0 / (float(constant) + bm_hit[0])
            if dn_hit is not None:
                score += 1.0 / (float(constant) + dn_hit[0])
            scored.append((float(score), iid, bm_hit, dn_hit))
        scored.sort(key=lambda item: (-item[0], item[1]))
        for rank, (score, iid, bm_hit, dn_hit) in enumerate(scored, start=1):
            rows.append(
                (
                    rid,
                    iid,
                    SOURCE_RRF,
                    score,
                    rank,
                    bm_hit[0] if bm_hit is not None else None,
                    bm_hit[1] if bm_hit is not None else None,
                    dn_hit[0] if dn_hit is not None else None,
                    dn_hit[1] if dn_hit is not None else None,
                    bm_hit is not None,
                    dn_hit is not None,
                    rank <= limit,
                )
            )
    return pl.DataFrame(rows, schema=FUSED_SCHEMA, orient="row").sort(
        [REQUEST_ID, "source_rank"]
    )


def rrf_top(fused: pl.DataFrame, *, limit: int = RRF_TOP_K) -> pl.DataFrame:
    """Top-limit выдача RRF с обязательными колонками кандидатов."""
    if type(limit) is not int or limit <= 0:
        raise ValueError(f"limit must be a positive int, got {limit!r}")
    return fused.filter(pl.col("source_rank") <= limit).sort(
        [REQUEST_ID, "source_rank"]
    )
