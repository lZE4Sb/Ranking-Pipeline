"""Контракты данных для таблиц ранжирования.

Ожидаемые таблицы:
- requests: ``request_id`` (+ ``query_text`` для задачи поиска)
- catalog: ``item_id``, ``title`` (можно не передавать в режиме provided)
- candidates: ``request_id``, ``item_id`` (+ опциональные численные признаки)
- judgments: ``request_id``, ``item_id``, ``label``
- events: ``user_id``, ``item_id``, ``event_type``, ``ts`` (история)
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

import numpy as np
import polars as pl

REQUEST_ID = "request_id"
ITEM_ID = "item_id"
LABEL = "label"
EVENT_COLUMNS = ("user_id", "item_id", "event_type", "ts")


def _require_columns(df: pl.DataFrame, required: list[str], table: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{table}: missing required columns {missing}")


def _require_string(df: pl.DataFrame, col: str, table: str) -> None:
    dtype = df.schema[col]
    if dtype != pl.String:
        raise TypeError(f"{table}.{col} must be String, got {dtype}")


def _require_no_nulls(df: pl.DataFrame, cols: Iterable[str], table: str) -> None:
    for col in cols:
        if df[col].null_count() > 0:
            raise ValueError(f"{table}.{col} contains nulls")


def _require_non_empty(df: pl.DataFrame, cols: Iterable[str], table: str) -> None:
    for col in cols:
        if (df[col].str.strip_chars() == "").any():
            raise ValueError(f"{table}.{col} contains empty values")


def _check_references(
    df: pl.DataFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame | None,
    table: str,
) -> None:
    known_requests = set(requests[REQUEST_ID].to_list())
    unknown_requests = sorted(
        {rid for rid in df[REQUEST_ID].to_list() if rid not in known_requests}
    )
    if unknown_requests:
        raise ValueError(f"{table}: unknown request_id values {unknown_requests}")

    if catalog is not None:
        known_items = set(catalog[ITEM_ID].to_list())
        unknown_items = sorted(
            {iid for iid in df[ITEM_ID].to_list() if iid not in known_items}
        )
        if unknown_items:
            raise ValueError(f"{table}: unknown item_id values {unknown_items}")


def validate_requests(requests: pl.DataFrame, *, require_query_text: bool = False) -> None:
    _require_columns(requests, [REQUEST_ID], "requests")
    _require_string(requests, REQUEST_ID, "requests")
    _require_no_nulls(requests, [REQUEST_ID], "requests")
    _require_non_empty(requests, [REQUEST_ID], "requests")
    if requests[REQUEST_ID].n_unique() != requests.height:
        raise ValueError("requests.request_id must be unique")
    if require_query_text:
        _require_columns(requests, ["query_text"], "requests")
        _require_string(requests, "query_text", "requests")
        _require_no_nulls(requests, ["query_text"], "requests")
        _require_non_empty(requests, ["query_text"], "requests")


def validate_catalog(catalog: pl.DataFrame, *, require_title: bool = True) -> None:
    _require_columns(catalog, [ITEM_ID], "catalog")
    _require_string(catalog, ITEM_ID, "catalog")
    _require_no_nulls(catalog, [ITEM_ID], "catalog")
    _require_non_empty(catalog, [ITEM_ID], "catalog")
    if catalog[ITEM_ID].n_unique() != catalog.height:
        raise ValueError("catalog.item_id must be unique")
    if require_title:
        _require_columns(catalog, ["title"], "catalog")
        _require_string(catalog, "title", "catalog")
        _require_no_nulls(catalog, ["title"], "catalog")
        _require_non_empty(catalog, ["title"], "catalog")


def validate_candidates(
    candidates: pl.DataFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame | None = None,
) -> None:
    _require_columns(candidates, [REQUEST_ID, ITEM_ID], "candidates")
    for col in (REQUEST_ID, ITEM_ID):
        _require_string(candidates, col, "candidates")
    _require_no_nulls(candidates, [REQUEST_ID, ITEM_ID], "candidates")
    _require_non_empty(candidates, [REQUEST_ID, ITEM_ID], "candidates")
    if LABEL in candidates.columns:
        raise ValueError("candidates must not contain a label column")
    if candidates.select([REQUEST_ID, ITEM_ID]).n_unique() != candidates.height:
        raise ValueError("candidates must have unique (request_id, item_id) pairs")
    _check_references(candidates, requests, catalog, "candidates")


def validate_judgments(
    judgments: pl.DataFrame,
    requests: pl.DataFrame,
    allowed_labels: Iterable[int],
    catalog: pl.DataFrame | None = None,
) -> None:
    _require_columns(judgments, [REQUEST_ID, ITEM_ID, LABEL], "judgments")
    for col in (REQUEST_ID, ITEM_ID):
        _require_string(judgments, col, "judgments")
    _require_no_nulls(judgments, [REQUEST_ID, ITEM_ID, LABEL], "judgments")
    _require_non_empty(judgments, [REQUEST_ID, ITEM_ID], "judgments")
    if not judgments.schema[LABEL].is_integer():
        raise TypeError(
            f"judgments.{LABEL} must have an integer dtype, got {judgments.schema[LABEL]}"
        )
    if judgments.select([REQUEST_ID, ITEM_ID]).n_unique() != judgments.height:
        raise ValueError("judgments must have unique (request_id, item_id) pairs")
    allowed = set()
    for value in allowed_labels:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"allowed_labels must be integers, got {value!r}")
        allowed.add(int(value))
    invalid = sorted(set(int(v) for v in judgments[LABEL].to_list()) - allowed)
    if invalid:
        raise ValueError(f"judgments.label contains invalid values {invalid}")
    _check_references(judgments, requests, catalog, "judgments")


def split_labeled_table(
    table: pl.DataFrame,
    *,
    feature_cols: list[str] | None = None,
    label_col: str = LABEL,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Разделить внешнюю размеченную LTR-таблицу на кандидатов и разметку.

    Разметка всегда возвращается с каноническими полями ``request_id``,
    ``item_id``, ``label``. Служебные поля и целевая колонка не могут попасть
    в признаки кандидатов.
    """
    _require_columns(table, [REQUEST_ID, ITEM_ID, label_col], "labeled table")
    if label_col != LABEL and LABEL in table.columns:
        raise ValueError(
            f"labeled table: conflicting label columns '{LABEL}' and '{label_col}'"
        )

    reserved = {REQUEST_ID, ITEM_ID, label_col, LABEL}
    if feature_cols is None:
        feature_cols = [col for col in table.columns if col not in reserved]
    else:
        feature_cols = list(feature_cols)
        blocked = [col for col in feature_cols if col in reserved]
        if blocked:
            raise ValueError(f"labeled table: forbidden feature columns {blocked}")
        missing = [col for col in feature_cols if col not in table.columns]
        if missing:
            raise ValueError(f"labeled table: missing feature columns {missing}")

    candidates = table.select([REQUEST_ID, ITEM_ID, *feature_cols])
    judgments = table.select(
        [REQUEST_ID, ITEM_ID, pl.col(label_col).alias(LABEL)]
    )
    return candidates, judgments


def _validate_ts_dtype(dtype, table: str = "events") -> None:
    if dtype.is_integer() or isinstance(dtype, pl.Datetime):
        return
    raise TypeError(f"{table}.ts must be integer or Datetime, got {dtype}")


def validate_events(events: pl.DataFrame) -> None:
    _require_columns(events, list(EVENT_COLUMNS), "events")
    for col in ("user_id", "item_id", "event_type"):
        _require_string(events, col, "events")
    _require_no_nulls(events, list(EVENT_COLUMNS), "events")
    _validate_ts_dtype(events.schema["ts"])


def filter_history(events: pl.DataFrame, as_of) -> pl.DataFrame:
    """Вернуть события строго до ``as_of`` (события на и после отсечки исключены).

    Допустимы только согласованные пары типов: целые ``ts`` и целая граница
    либо ``Datetime`` и ``datetime`` с согласованным часовым поясом.
    """
    validate_events(events)
    ts_dtype = events.schema["ts"]

    if ts_dtype.is_integer():
        if type(as_of) is not int:
            raise TypeError(
                f"as_of must be int for integer ts, got {type(as_of).__name__}"
            )
    else:
        if not isinstance(as_of, datetime):
            raise TypeError(
                f"as_of must be datetime for Datetime ts, got {type(as_of).__name__}"
            )
        if ts_dtype.time_zone is None:
            if as_of.tzinfo is not None:
                raise ValueError("as_of must be naive for naive Datetime ts")
        elif as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware for tz-aware Datetime ts")

    return events.filter(pl.col("ts") < pl.lit(as_of))


def validate_vectors(
    vectors: pl.DataFrame,
    *,
    id_column: str,
    vector_column: str = "vector",
    dim: int | None = None,
) -> None:
    """Проверить векторы: уникальные строковые ID, единая размерность, конечность."""
    _require_columns(vectors, [id_column, vector_column], "vectors")
    _require_string(vectors, id_column, "vectors")
    _require_no_nulls(vectors, [id_column, vector_column], "vectors")
    if vectors[id_column].n_unique() != vectors.height:
        raise ValueError(f"vectors.{id_column} must be unique")

    seen_dim: int | None = dim
    for row_id, value in zip(vectors[id_column].to_list(), vectors[vector_column].to_list()):
        arr = np.asarray(value, dtype=float)
        if arr.ndim != 1:
            raise ValueError(f"vectors.{vector_column} for {row_id} must be 1-D")
        if seen_dim is None:
            seen_dim = arr.shape[0]
        if arr.shape[0] != seen_dim:
            raise ValueError(
                f"vectors.{vector_column} for {row_id} has dimension {arr.shape[0]}, "
                f"expected {seen_dim}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"vectors.{vector_column} for {row_id} contains non-finite values")
    if dim is not None and seen_dim != dim:
        raise ValueError(f"vectors.{vector_column} has dimension {seen_dim}, expected {dim}")


def validate_dataset(
    requests: pl.DataFrame,
    candidates: pl.DataFrame,
    judgments: pl.DataFrame,
    *,
    allowed_labels: Iterable[int],
    catalog: pl.DataFrame | None = None,
    require_query_text: bool = False,
    require_catalog: bool = False,
) -> None:
    """Проверить все таблицы и связи между ними."""
    if require_catalog and catalog is None:
        raise ValueError("catalog is required for this task")
    validate_requests(requests, require_query_text=require_query_text)
    if catalog is not None:
        validate_catalog(catalog, require_title=True)
    validate_candidates(candidates, requests, catalog)
    validate_judgments(judgments, requests, allowed_labels, catalog)
