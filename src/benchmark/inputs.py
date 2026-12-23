"""Подготовка общих входов benchmark A: train folds, BM25 и признаки v1."""

from __future__ import annotations

import time
from dataclasses import dataclass

import polars as pl

from src.benchmark.folds import build_request_folds
from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.features import FEATURE_COLUMNS, build_features
from src.retrieval.bm25 import build_index, catalog_sha256, retrieve, score_pairs

KEYS = [REQUEST_ID, ITEM_ID]


@dataclass
class BenchmarkInputs:
    train_ids: tuple[str, ...]
    requests: pl.DataFrame
    folds: pl.DataFrame
    fold_metadata: dict
    fold_map: dict[str, int]
    judgments: pl.DataFrame
    judged_xy: pl.DataFrame
    judged_features: pl.DataFrame
    candidates: pl.DataFrame
    candidate_features: pl.DataFrame
    bm25_judged_predictions: pl.DataFrame
    bm25_candidate_predictions: pl.DataFrame
    empty_requests: tuple[str, ...]
    catalog_sha256: str
    index: object
    prep_timings: dict


def prepare_benchmark_inputs(cfg, prepared, *, with_index: bool = True) -> BenchmarkInputs:
    """Собрать общие данные benchmark один раз (только split=train)."""
    if prepared.adapter != "wands" or prepared.task != "search":
        raise NotImplementedError("benchmark A is implemented for WANDS search")
    timings = {}
    t0 = time.perf_counter()
    train_ids = prepared.request_splits.filter(pl.col("split") == "train")[
        REQUEST_ID
    ].to_list()
    train_ids = tuple(sorted(str(x) for x in train_ids))
    requests = (
        prepared.dataset.requests.filter(pl.col(REQUEST_ID).is_in(train_ids))
        .select([REQUEST_ID, "query_text"])
        .sort(REQUEST_ID)
    )
    if requests.height != len(train_ids):
        raise ValueError("train request ids are not covered by dataset.requests")
    folds, fold_meta = build_request_folds(
        requests,
        n_folds=int(cfg.benchmark.folds),
        seed=int(cfg.benchmark.get("fold_seed", cfg.general.seed)),
    )
    if set(folds[REQUEST_ID].to_list()) != set(train_ids):
        raise ValueError("folds do not cover all train requests")
    fold_map = dict(folds.select([REQUEST_ID, "fold"]).iter_rows())
    timings["folds_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    catalog = prepared.dataset.catalog
    if with_index:
        index = build_index(catalog, cfg.retrieval)
    else:
        index = None
    timings["build_index_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    candidates = retrieve(
        index, requests, k=int(cfg.retrieval.k)
    ) if index is not None else pl.DataFrame()
    timings["retrieve_sec"] = time.perf_counter() - t0
    if index is not None:
        timings["candidate_rows"] = int(candidates.height)
        timings["candidate_requests"] = int(candidates[REQUEST_ID].n_unique())
        timings["empty_requests"] = int(
            len(set(train_ids) - set(candidates[REQUEST_ID].unique().to_list()))
        )

    t0 = time.perf_counter()
    judgments = (
        prepared.judgments.filter(pl.col("split") == "train")
        .select([REQUEST_ID, ITEM_ID, LABEL])
        .sort(KEYS)
    )
    if set(judgments[REQUEST_ID].unique().to_list()) - set(train_ids):
        raise ValueError("train judgments contain non-train requests")
    if prepared.request_splits.filter(pl.col("split") != "train").select(
        REQUEST_ID
    ).join(judgments, on=REQUEST_ID, how="semi").height:
        raise ValueError("judgments mix train and non-train splits")
    timings["judgments_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    judged_features = build_features(
        judgments.select(KEYS), requests, catalog
    ).sort(KEYS)
    judged_xy = judged_features.join(
        judgments.select([*KEYS, LABEL]), on=KEYS, how="inner", validate="1:1"
    ).sort(KEYS)
    if judged_xy.height != judgments.height:
        raise ValueError("test/train judgment join failed")
    candidate_features = build_features(
        candidates.select(KEYS), requests, catalog
    ).sort(KEYS)
    timings["features_sec"] = time.perf_counter() - t0

    if index is not None:
        t0 = time.perf_counter()
        bm25_judged = score_pairs(index, requests, judgments.select(KEYS)).select(
            [*KEYS, "score"]
        ).sort(KEYS)
        bm25_candidates = (
            candidates.select([*KEYS, pl.col("source_score").alias("score")])
            .sort(KEYS)
        )
        timings["bm25_scores_sec"] = time.perf_counter() - t0
        empty_requests = tuple(
            sorted(set(train_ids) - set(candidates[REQUEST_ID].unique().to_list()))
        )
    else:
        bm25_judged = pl.DataFrame()
        bm25_candidates = pl.DataFrame()
        empty_requests = ()

    return BenchmarkInputs(
        train_ids=train_ids,
        requests=requests,
        folds=folds,
        fold_metadata=fold_meta,
        fold_map=fold_map,
        judgments=judgments,
        judged_xy=judged_xy,
        judged_features=judged_features,
        candidates=candidates,
        candidate_features=candidate_features,
        bm25_judged_predictions=bm25_judged,
        bm25_candidate_predictions=bm25_candidates,
        empty_requests=empty_requests,
        catalog_sha256=catalog_sha256(catalog) if index is not None else "",
        index=index,
        prep_timings=timings,
    )


def pairlogit_pair_stats(judgments: pl.DataFrame, *, max_pairs: int) -> dict:
    """Число пар с разными оценками внутри запросов и верхняя граница лимита."""
    counts = judgments.group_by(REQUEST_ID).agg(
        (pl.col(LABEL) == 0).sum().alias("n0"),
        (pl.col(LABEL) == 1).sum().alias("n1"),
        (pl.col(LABEL) == 2).sum().alias("n2"),
    )
    counts = counts.with_columns(
        (
            pl.col("n0") * pl.col("n1")
            + pl.col("n0") * pl.col("n2")
            + pl.col("n1") * pl.col("n2")
        ).alias("pairs")
    )
    total_pairs = int(counts["pairs"].sum())
    max_group_pairs = int(counts["pairs"].max()) if counts.height else 0
    capped_sum = int(counts["pairs"].clip(upper_bound=max_pairs).sum())
    return {
        "max_pairs": int(max_pairs),
        "total_pairs": total_pairs,
        "max_group_pairs": max_group_pairs,
        "capped_sum": capped_sum,
    }
