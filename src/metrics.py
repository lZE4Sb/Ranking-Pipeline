"""Реестр метрик ранжирования с явными знаменателями и протоколами."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID, validate_judgments

PREDICTION_COLUMNS = [REQUEST_ID, ITEM_ID, "score"]
PROTOCOL_METRICS = {
    "judged_pool": ("ndcg",),
    "full_catalog": ("recall", "mrr", "judged"),
}


@dataclass
class MetricResult:
    """Результат одной метрики: по запросам и агрегат."""

    name: str
    metric: str
    k: int
    min_label: int | None
    per_request: pl.DataFrame
    value: float | None
    n_total: int
    n_scored: int
    exclusions: dict[str, int]
    diagnostics: dict[str, float | int | None] = field(default_factory=dict)


def _as_request_ids(request_ids) -> list[str]:
    ids = request_ids.to_list() if isinstance(request_ids, pl.Series) else list(request_ids)
    if any(not isinstance(rid, str) for rid in ids):
        raise TypeError("request_ids must contain strings")
    if len(set(ids)) != len(ids):
        raise ValueError("request_ids must be unique")
    return ids


def _validate_k(k) -> None:
    if type(k) is not int or k <= 0:
        raise ValueError(f"k must be a positive int, got {k!r}")


def _validate_min_label(min_label) -> None:
    if type(min_label) is not int:
        raise ValueError(f"min_label must be an int, got {min_label!r}")


def _check_single_split(*frames: pl.DataFrame) -> None:
    seen: set[str] = set()
    for frame in frames:
        if "split" not in frame.columns:
            continue
        series = frame["split"]
        if series.null_count() > 0:
            raise ValueError("split column contains nulls")
        seen.update(series.unique().to_list())
    if len(seen) > 1:
        raise ValueError("one metric calculation must cover exactly one split")


def _validate_predictions(predictions: pl.DataFrame, ids: list[str]) -> None:
    missing = [c for c in PREDICTION_COLUMNS if c not in predictions.columns]
    if missing:
        raise ValueError(f"predictions: missing required columns {missing}")
    for col in (REQUEST_ID, ITEM_ID):
        dtype = predictions.schema[col]
        if dtype != pl.String:
            raise TypeError(f"predictions.{col} must be String, got {dtype}")
    score_dtype = predictions.schema["score"]
    if not score_dtype.is_numeric() or score_dtype == pl.Boolean:
        raise TypeError(f"predictions.score must be numeric, got {score_dtype}")
    if (
        predictions[REQUEST_ID].null_count()
        + predictions[ITEM_ID].null_count()
        + predictions["score"].null_count()
        > 0
    ):
        raise ValueError("predictions contain nulls")
    if predictions.select([REQUEST_ID, ITEM_ID]).n_unique() != predictions.height:
        raise ValueError("predictions must have unique (request_id, item_id) pairs")
    unknown = sorted(set(predictions[REQUEST_ID].to_list()) - set(ids))
    if unknown:
        raise ValueError(f"predictions contain unknown request_id values {unknown}")
    arr = predictions["score"].cast(pl.Float64).to_numpy()
    if not np.isfinite(arr).all():
        raise ValueError("predictions.score must be finite")


def _prepare_judgments(judgments: pl.DataFrame, ids: list[str]) -> pl.DataFrame:
    missing = [c for c in (REQUEST_ID, ITEM_ID, LABEL) if c not in judgments.columns]
    if missing:
        raise ValueError(f"judgments: missing required columns {missing}")

    raw_ids = judgments[REQUEST_ID].to_list()
    allowed = sorted(set(judgments[LABEL].drop_nulls().to_list()))
    all_ids = sorted(set(ids) | {rid for rid in raw_ids if isinstance(rid, str)})
    requests = pl.DataFrame({REQUEST_ID: all_ids}, schema={REQUEST_ID: pl.String})
    validate_judgments(judgments, requests, allowed, catalog=None)

    if not ids:
        return judgments.head(0)
    return judgments.filter(pl.col(REQUEST_ID).is_in(ids))


def _sorted_predictions(predictions: pl.DataFrame, ids: list[str]) -> pl.DataFrame:
    _validate_predictions(predictions, ids)
    sorted_df = predictions.select(PREDICTION_COLUMNS).sort(
        by=[REQUEST_ID, "score", ITEM_ID],
        descending=[False, True, False],
        maintain_order=True,
    )
    return sorted_df.with_columns(
        pl.col(ITEM_ID).cum_count().over(REQUEST_ID).alias("rank")
    )


def _binary_prepare(
    ids: list[str],
    predictions: pl.DataFrame,
    judgments: pl.DataFrame,
    k: int,
    min_label: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    _validate_k(k)
    _validate_min_label(min_label)
    _check_single_split(predictions, judgments)
    sorted_all = _sorted_predictions(predictions, ids)
    judged = _prepare_judgments(judgments, ids)
    top = sorted_all.filter(pl.col("rank") <= k).join(
        judged.select([REQUEST_ID, ITEM_ID, LABEL]),
        on=[REQUEST_ID, ITEM_ID],
        how="left",
    )
    top = top.with_columns(pl.col(LABEL).is_not_null().alias("has_judgment"))
    return sorted_all, judged, top


def _make_result(
    metric: str,
    k: int,
    min_label: int | None,
    ids: list[str],
    values: list[float | None],
    statuses: list[str],
    exclusions: dict[str, int],
    diagnostics: dict[str, float | int | None] | None = None,
) -> MetricResult:
    scored = [value for value in values if value is not None]
    value = float(sum(scored) / len(scored)) if scored else None
    per_request = pl.DataFrame(
        {REQUEST_ID: ids, "value": values, "status": statuses},
        schema={
            REQUEST_ID: pl.String,
            "value": pl.Float64,
            "status": pl.String,
        },
    )
    name = f"ndcg@{k}" if metric == "ndcg" else f"{metric}@{k}_min_label={min_label}"
    return MetricResult(
        name=name,
        metric=metric,
        k=k,
        min_label=min_label,
        per_request=per_request,
        value=value,
        n_total=len(ids),
        n_scored=len(scored),
        exclusions=exclusions,
        diagnostics=diagnostics or {},
    )


def _positive_counts(judged: pl.DataFrame, min_label: int) -> dict[str, int]:
    counts = (
        judged.filter(pl.col(LABEL) >= min_label)
        .group_by(REQUEST_ID)
        .len()
    )
    return {rid: count for rid, count in counts.iter_rows()}


def recall_at_k(
    request_ids,
    predictions: pl.DataFrame,
    judgments: pl.DataFrame,
    k: int,
    *,
    min_label: int = 1,
) -> MetricResult:
    """Recall@K по известным положительным объектам (label >= min_label)."""
    ids = _as_request_ids(request_ids)
    _, judged, top = _binary_prepare(ids, predictions, judgments, k, min_label)
    positive_counts = _positive_counts(judged, min_label)
    hits = (
        top.filter(pl.col("has_judgment") & (pl.col(LABEL) >= min_label))
        .group_by(REQUEST_ID)
        .len()
    )
    hit_map = {rid: count for rid, count in hits.iter_rows()}

    values: list[float | None] = []
    statuses: list[str] = []
    exclusions = {"no_known_positives": 0}
    for rid in ids:
        n_positive = positive_counts.get(rid, 0)
        if n_positive == 0:
            values.append(None)
            statuses.append("no_known_positives")
            exclusions["no_known_positives"] += 1
        else:
            values.append(hit_map.get(rid, 0) / n_positive)
            statuses.append("scored")
    return _make_result("recall", k, min_label, ids, values, statuses, exclusions)


def mrr_at_k(
    request_ids,
    predictions: pl.DataFrame,
    judgments: pl.DataFrame,
    k: int,
    *,
    min_label: int = 1,
) -> MetricResult:
    """MRR@K: обратная позиция первого известного позитива в top-K."""
    ids = _as_request_ids(request_ids)
    _, judged, top = _binary_prepare(ids, predictions, judgments, k, min_label)
    positive_counts = _positive_counts(judged, min_label)
    first_rank = (
        top.filter(pl.col("has_judgment") & (pl.col(LABEL) >= min_label))
        .group_by(REQUEST_ID)
        .agg(pl.col("rank").min().alias("first_rank"))
    )
    rr_map = {rid: 1.0 / rank for rid, rank in first_rank.iter_rows()}

    values: list[float | None] = []
    statuses: list[str] = []
    exclusions = {"no_known_positives": 0}
    for rid in ids:
        n_positive = positive_counts.get(rid, 0)
        if n_positive == 0:
            values.append(None)
            statuses.append("no_known_positives")
            exclusions["no_known_positives"] += 1
        else:
            values.append(rr_map.get(rid, 0.0))
            statuses.append("scored")
    return _make_result("mrr", k, min_label, ids, values, statuses, exclusions)


def judged_at_k(
    request_ids,
    predictions: pl.DataFrame,
    judgments: pl.DataFrame,
    k: int,
) -> MetricResult:
    """Judged@K: доля результатов с известной меткой (включая label=0)."""
    ids = _as_request_ids(request_ids)
    _validate_k(k)
    _check_single_split(predictions, judgments)
    sorted_all = _sorted_predictions(predictions, ids)
    judged = _prepare_judgments(judgments, ids)

    judged_keys = judged.select(
        [REQUEST_ID, ITEM_ID, pl.lit(True).alias("has_judgment")]
    )
    top = sorted_all.filter(pl.col("rank") <= k).join(
        judged_keys, on=[REQUEST_ID, ITEM_ID], how="left"
    )
    top = top.with_columns(pl.col("has_judgment").fill_null(False))
    length_map = dict(top.group_by(REQUEST_ID).len().iter_rows())
    judged_map = dict(
        top.filter(pl.col("has_judgment")).group_by(REQUEST_ID).len().iter_rows()
    )

    values: list[float | None] = []
    statuses: list[str] = []
    exclusions = {"empty_output": 0}
    actual_lengths: list[int] = []
    for rid in ids:
        length = length_map.get(rid, 0)
        actual_lengths.append(length)
        if length == 0:
            values.append(None)
            statuses.append("empty_output")
            exclusions["empty_output"] += 1
        else:
            values.append(judged_map.get(rid, 0) / length)
            statuses.append("scored")

    mean_length = float(sum(actual_lengths) / len(actual_lengths)) if ids else None
    diagnostics = {
        "empty_outputs": exclusions["empty_output"],
        "mean_actual_length": mean_length,
    }
    return _make_result(
        "judged", k, None, ids, values, statuses, exclusions, diagnostics
    )


def ndcg_at_k(
    request_ids,
    predictions: pl.DataFrame,
    judgments: pl.DataFrame,
    k: int,
) -> MetricResult:
    """NDCG@K для полностью размеченных групп judged_pool."""
    ids = _as_request_ids(request_ids)
    _validate_k(k)
    _check_single_split(predictions, judgments)
    sorted_all = _sorted_predictions(predictions, ids)
    judged = _prepare_judgments(judgments, ids)

    if judged.height > 0:
        min_label_value = judged[LABEL].min()
        max_label_value = judged[LABEL].max()
        if min_label_value < 0:
            raise ValueError("NDCG labels must be non-negative")
        try:
            max_gain = 2.0 ** int(max_label_value)
        except OverflowError as exc:
            raise ValueError("NDCG label too large: gain overflows") from exc
        if not math.isfinite(max_gain):
            raise ValueError("NDCG label too large: gain overflows")

    pred_pairs = sorted_all.select([REQUEST_ID, ITEM_ID])
    judg_pairs = judged.select([REQUEST_ID, ITEM_ID])
    missing = pred_pairs.join(judg_pairs, on=[REQUEST_ID, ITEM_ID], how="anti")
    extra = judg_pairs.join(pred_pairs, on=[REQUEST_ID, ITEM_ID], how="anti")
    if missing.height or extra.height:
        raise ValueError(
            "judged_pool requires identical (request_id, item_id) sets in "
            f"predictions and judgments; missing={missing.height}, extra={extra.height}"
        )

    gain_expr = pl.lit(2.0) ** pl.col(LABEL).cast(pl.Float64) - 1.0
    log2 = math.log(2.0)

    top = sorted_all.filter(pl.col("rank") <= k).join(
        judged.select([REQUEST_ID, ITEM_ID, LABEL]),
        on=[REQUEST_ID, ITEM_ID],
        how="left",
    )
    top = top.with_columns(
        gain_expr.alias("gain"),
        (
            1.0
            / ((pl.col("rank").cast(pl.Float64) + 1.0).log() / log2)
        ).alias("discount"),
    ).with_columns((pl.col("gain") * pl.col("discount")).alias("dcg_part"))
    dcg_map = dict(
        top.group_by(REQUEST_ID)
        .agg(pl.col("dcg_part").sum().alias("dcg"))
        .iter_rows()
    )

    ideal = (
        judged.sort([REQUEST_ID, LABEL], descending=[False, True])
        .with_columns(
            pl.col(ITEM_ID).cum_count().over(REQUEST_ID).alias("ideal_rank")
        )
        .filter(pl.col("ideal_rank") <= k)
    )
    ideal = ideal.with_columns(
        gain_expr.alias("gain"),
        (
            1.0
            / ((pl.col("ideal_rank").cast(pl.Float64) + 1.0).log() / log2)
        ).alias("discount"),
    ).with_columns((pl.col("gain") * pl.col("discount")).alias("idcg_part"))
    idcg_map = dict(
        ideal.group_by(REQUEST_ID)
        .agg(pl.col("idcg_part").sum().alias("idcg"))
        .iter_rows()
    )

    values: list[float | None] = []
    statuses: list[str] = []
    exclusions = {"zero_idcg": 0}
    for rid in ids:
        dcg = dcg_map.get(rid, 0.0)
        idcg = idcg_map.get(rid, 0.0)
        if not math.isfinite(dcg) or not math.isfinite(idcg):
            raise ValueError("NDCG DCG/IDCG sum overflow: non-finite gain sum")
        if idcg == 0.0:
            values.append(None)
            statuses.append("zero_idcg")
            exclusions["zero_idcg"] += 1
        else:
            values.append(dcg / idcg)
            statuses.append("scored")
    return _make_result("ndcg", k, None, ids, values, statuses, exclusions)


METRICS = {
    "recall": recall_at_k,
    "mrr": mrr_at_k,
    "judged": judged_at_k,
    "ndcg": ndcg_at_k,
}


def evaluate_metrics(
    metric_names,
    request_ids,
    predictions: pl.DataFrame,
    judgments: pl.DataFrame,
    *,
    k: int,
    min_label: int = 1,
) -> dict[str, MetricResult]:
    """Посчитать набор метрик по именам на одном split."""
    results = {}
    for name in metric_names:
        if name not in METRICS:
            raise ValueError(
                f"unknown metric {name!r}; available: {sorted(METRICS)}"
            )
        if name in ("recall", "mrr"):
            result = METRICS[name](
                request_ids, predictions, judgments, k, min_label=min_label
            )
        else:
            result = METRICS[name](request_ids, predictions, judgments, k)
        results[name] = result
    return results


def evaluate_protocol(
    protocol: str,
    request_ids,
    predictions: pl.DataFrame,
    judgments: pl.DataFrame,
    *,
    k: int,
    min_label: int = 1,
    metrics=None,
) -> dict[str, MetricResult]:
    """Посчитать метрики, разрешённые для протокола (результаты раздельно)."""
    if protocol not in PROTOCOL_METRICS:
        raise ValueError(
            f"unknown protocol {protocol!r}; available: {sorted(PROTOCOL_METRICS)}"
        )
    allowed = PROTOCOL_METRICS[protocol]
    chosen = list(metrics) if metrics is not None else list(allowed)
    forbidden = [name for name in chosen if name not in allowed]
    if forbidden:
        raise ValueError(
            f"metrics {forbidden} are not allowed in protocol {protocol!r}"
        )
    return evaluate_metrics(
        chosen, request_ids, predictions, judgments, k=k, min_label=min_label
    )
