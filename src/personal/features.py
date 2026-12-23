"""Признаки personal_v1, метки и пересортировка гибридной сотни (этап 12b)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.features import (
    FEATURE_COLUMNS_PERSONAL_V1,
    FEATURE_SCHEMA_VERSION_PERSONAL_V1,
)
from src.personal.als import EVENT_WEIGHT
from src.retailrocket.io import DAY_MS
from src.retailrocket.prepare import REQUEST_COLUMNS
from src.retailrocket.sources import build_user_recents

PERSONAL_FEATURE_COLUMNS = tuple(FEATURE_COLUMNS_PERSONAL_V1)
PERSONAL_SCHEMA_VERSION = FEATURE_SCHEMA_VERSION_PERSONAL_V1


def build_personal_features(
    slice_dir,
    candidates: pl.DataFrame,
    *,
    cutoff_ms: int,
) -> tuple[pl.DataFrame, dict]:
    """Построить 11 признаков на всех запросах по hybrid-кандидатам; judgments не читаются."""
    t0 = time.perf_counter()
    slice_dir = Path(slice_dir)
    requests = pl.read_parquet(slice_dir / "requests.parquet").select(REQUEST_COLUMNS)
    history = pl.read_parquet(slice_dir / "history_events.parquet")
    catalog = pl.read_parquet(slice_dir / "catalog.parquet", columns=[ITEM_ID])
    if candidates.height == 0 or "source" not in candidates.columns:
        empty = pl.DataFrame(
            schema={
                REQUEST_ID: pl.String,
                ITEM_ID: pl.String,
                **{name: pl.Float64 for name in PERSONAL_FEATURE_COLUMNS},
            }
        )
        return empty, {
            "schema_version": PERSONAL_SCHEMA_VERSION,
            "feature_names": list(PERSONAL_FEATURE_COLUMNS),
            "rows": 0,
            "requests": int(requests.height),
            "empty_requests": int(requests.height),
            "timings": {"features_sec": time.perf_counter() - t0},
            "judgments_not_read": True,
        }
    hybrid = (
        candidates.filter(pl.col("source") == "hybrid")
        .select(
            [
                REQUEST_ID,
                ITEM_ID,
                pl.col("final_rank").cast(pl.Int64).alias("hybrid_rank"),
                "origin",
                pl.col("als_dot").cast(pl.Float64),
            ]
        )
        .sort([REQUEST_ID, "hybrid_rank"])
    )
    if hybrid.height == 0:
        empty = pl.DataFrame(
            schema={
                REQUEST_ID: pl.String,
                ITEM_ID: pl.String,
                **{name: pl.Float64 for name in PERSONAL_FEATURE_COLUMNS},
            }
        )
        return empty, {
            "schema_version": PERSONAL_SCHEMA_VERSION,
            "feature_names": list(PERSONAL_FEATURE_COLUMNS),
            "rows": 0,
            "requests": int(requests.height),
            "empty_requests": int(requests.height),
            "timings": {"features_sec": time.perf_counter() - t0},
            "judgments_not_read": True,
        }
    base = hybrid.join(
        requests.select([REQUEST_ID, "user_id"]), on=REQUEST_ID, how="left"
    )
    if base["user_id"].null_count():
        raise ValueError("hybrid candidates contain unknown request_id")
    base = base.with_columns(
        (pl.col("origin") == "pop_backfill").cast(pl.Int64).alias("is_pop_backfill")
    )

    # Статистика пар H: last_ts, число событий, сила действия.
    history_weighted = history.with_columns(
        pl.col("event_type").replace_strict(EVENT_WEIGHT).cast(pl.Int64).alias("w")
    )
    pair = history_weighted.group_by(["user_id", ITEM_ID]).agg(
        pl.col("ts").max().alias("last_ts"),
        pl.len().cast(pl.Int64).alias("events_ui"),
        pl.col("w").max().cast(pl.Int64).alias("max_action_ui"),
    )
    base = base.join(pair, on=["user_id", ITEM_ID], how="left")
    seen = pl.col("last_ts").is_not_null()
    base = base.with_columns(
        seen.cast(pl.Int64).alias("seen"),
        pl.when(seen)
        .then((cutoff_ms - pl.col("last_ts").cast(pl.Float64)) / float(DAY_MS))
        .otherwise(pl.lit(29.0))
        .alias("days_since_last"),
        pl.col("events_ui").fill_null(0).cast(pl.Int64),
        pl.col("max_action_ui").fill_null(0).cast(pl.Int64),
    )
    # Длина истории пользователя.
    counts = (
        history.select(["user_id", ITEM_ID]).unique().group_by("user_id").len()
    ).rename({"len": "n_user_items"})
    base = base.join(counts, on="user_id", how="left").with_columns(
        pl.col("n_user_items").fill_null(0).cast(pl.Int64)
    )
    # Ранг в полной истории пользователя (1..), 0 вне истории.
    recents = build_user_recents(history, requests).select(
        ["user_id", ITEM_ID, pl.col("recent_rank").cast(pl.Int64).alias("recent_rank0")]
    )
    base = base.join(recents, on=["user_id", ITEM_ID], how="left").with_columns(
        pl.col("recent_rank0").fill_null(0).cast(pl.Int64)
    )
    # log1p числа уникальных пользователей с просмотром товара.
    view_counts = (
        history.filter(pl.col("event_type") == "viewed")
        .group_by(ITEM_ID)
        .agg(pl.col("user_id").n_unique().cast(pl.Int64).alias("_view_users"))
    )
    base = base.join(view_counts, on=ITEM_ID, how="left")
    view_log = np.log1p(
        base["_view_users"].fill_null(0).to_numpy().astype(np.float64)
    )
    base = base.with_columns(pl.Series("views_users_log", view_log, dtype=pl.Float64))
    # Ранг в первой сотне новых ALS-кандидатов.
    unseen = (
        candidates.filter(pl.col("source") == "novel_als")
        .select(
            [
                REQUEST_ID,
                ITEM_ID,
                pl.col("final_rank").cast(pl.Int64).alias("als_unseen_rank0"),
            ]
        )
    )
    base = base.join(unseen, on=[REQUEST_ID, ITEM_ID], how="left").with_columns(
        pl.col("als_unseen_rank0").fill_null(0).cast(pl.Int64)
    )
    base = base.with_columns(
        pl.col("hybrid_rank").cast(pl.Float64),
        pl.col("recent_rank0").cast(pl.Float64),
        pl.col("als_dot").cast(pl.Float64),
        pl.col("seen").cast(pl.Float64),
        pl.col("events_ui").cast(pl.Float64),
        pl.col("max_action_ui").cast(pl.Float64),
        pl.col("n_user_items").cast(pl.Float64),
        pl.col("als_unseen_rank0").cast(pl.Float64),
        pl.col("is_pop_backfill").cast(pl.Float64),
        pl.col("days_since_last").cast(pl.Float64),
        pl.col("views_users_log").cast(pl.Float64),
    )
    features = (
        base.select([REQUEST_ID, ITEM_ID, *PERSONAL_FEATURE_COLUMNS])
        .sort([REQUEST_ID, "hybrid_rank"])
    )
    if features.null_count().to_numpy().sum():
        raise ValueError("personal features contain nulls")
    matrix = features.select(list(PERSONAL_FEATURE_COLUMNS)).to_numpy()
    if not np.isfinite(matrix).all():
        raise ValueError("personal features contain non-finite values")
    catalog_ids = set(catalog[ITEM_ID].to_list())
    if features.height and (
        features.height != hybrid.height
        or features.select([REQUEST_ID, ITEM_ID]).n_unique() != features.height
    ):
        raise ValueError("personal feature keys do not match hybrid candidates")
    if hybrid.height and not hybrid[ITEM_ID].is_in(list(catalog_ids)).all():
        raise ValueError("hybrid candidate outside catalog")
    request_ids = set(requests[REQUEST_ID].to_list())
    empty_requests = len(request_ids - set(hybrid[REQUEST_ID].to_list()))
    diag = {
        "schema_version": PERSONAL_SCHEMA_VERSION,
        "feature_names": list(PERSONAL_FEATURE_COLUMNS),
        "rows": int(features.height),
        "requests": int(requests.height),
        "empty_requests": int(empty_requests),
        "timings": {"features_sec": time.perf_counter() - t0},
        "judgments_not_read": True,
    }
    return features, diag


def build_binary_labels(
    features: pl.DataFrame, judgments: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Метка 1 для любого будущего события, иначе 0; исходные степени сохраняются."""
    keys = features.select([REQUEST_ID, ITEM_ID])
    j = judgments.select([REQUEST_ID, ITEM_ID, LABEL]).unique().sort([REQUEST_ID, ITEM_ID])
    joined = (
        keys.with_row_index("_row")
        .join(j, on=[REQUEST_ID, ITEM_ID], how="left")
        .sort("_row")
    )
    raw = joined[LABEL].fill_null(0).cast(pl.Int64)
    binary = (raw > 0).cast(pl.Int64)
    ordered_keys = joined.select([REQUEST_ID, ITEM_ID])
    labels = ordered_keys.with_columns(binary.alias(LABEL))
    raw_labels = ordered_keys.with_columns(raw.alias("raw_label"))
    if labels.height != keys.height or labels[LABEL].null_count():
        raise ValueError("1:1 candidate label join failed")
    if labels.select([REQUEST_ID, ITEM_ID]).n_unique() != labels.height:
        raise ValueError("feature keys are not unique")
    diag = {
        "rows": int(labels.height),
        "positives": int(binary.sum()),
        "raw_label_counts": {
            str(k): int(v)
            for k, v in raw_labels.group_by("raw_label").len().iter_rows()
        },
    }
    return labels, raw_labels, diag


def apply_ranker_to_hybrid(
    loaded_ranker,
    features: pl.DataFrame,
    hybrid: pl.DataFrame,
) -> tuple[pl.DataFrame, dict]:
    """Пересортировать ровно ту же сотню: score desc, hybrid rank asc, item_id asc."""
    from src.ranking import predict_loaded_ranker

    if loaded_ranker.feature_schema_version != PERSONAL_SCHEMA_VERSION:
        raise ValueError("ranker must use personal_v1 schema")
    if hybrid.height == 0:
        return pl.DataFrame(schema=hybrid.schema), {
            "rows": 0,
            "requests": 0,
            "tie_break": "ranker_score desc, hybrid_rank asc, item_id asc",
            "candidate_set_changed": False,
        }
    preds = predict_loaded_ranker(loaded_ranker, features)
    if preds.height != hybrid.height:
        raise ValueError("prediction count differs from hybrid candidate count")
    merged = hybrid.join(
        preds.rename({"score": "ranker_score"}), on=[REQUEST_ID, ITEM_ID], how="inner"
    )
    if merged.height != hybrid.height:
        raise ValueError("predictions changed hybrid candidate keys")
    if merged["ranker_score"].null_count() or not np.isfinite(
        merged["ranker_score"].to_numpy()
    ).all():
        raise ValueError("ranker produced missing scores")
    merged = merged.with_columns(pl.col("final_rank").cast(pl.Int64).alias("hybrid_rank"))
    ranked = (
        merged.sort(
            [REQUEST_ID, "ranker_score", "hybrid_rank", ITEM_ID],
            descending=[False, True, False, False],
        )
        .with_columns(
            pl.lit("hybrid_ranked").alias("source"),
            pl.lit("main").alias("protocol"),
            pl.col(ITEM_ID).cum_count().over(REQUEST_ID).cast(pl.Int64).alias("final_rank"),
        )
        .with_columns(pl.col("final_rank").alias("source_rank"))
    )
    if ranked.select([REQUEST_ID, ITEM_ID]).n_unique() != ranked.height:
        raise ValueError("ranked candidates contain duplicates")
    original = hybrid.select(
        [REQUEST_ID, ITEM_ID, pl.col("final_rank").alias("hybrid_rank")]
    )
    check = ranked.select([REQUEST_ID, ITEM_ID]).join(
        original.select([REQUEST_ID, ITEM_ID]), on=[REQUEST_ID, ITEM_ID], how="anti"
    )
    if check.height:
        raise ValueError("ranked candidates changed the candidate set")
    diag = {
        "rows": int(ranked.height),
        "requests": int(ranked[REQUEST_ID].n_unique()),
        "tie_break": "ranker_score desc, hybrid_rank asc, item_id asc",
        "candidate_set_changed": False,
    }
    return ranked, diag
