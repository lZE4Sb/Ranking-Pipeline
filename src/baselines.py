"""Детерминированные baseline-оценки без использования разметки."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID


def _validate_keys(candidates: pl.DataFrame) -> None:
    missing = [c for c in (REQUEST_ID, ITEM_ID) if c not in candidates.columns]
    if missing:
        raise ValueError(f"candidates: missing required columns {missing}")
    if LABEL in candidates.columns:
        raise ValueError("baseline candidates must not contain a label column")
    for col in (REQUEST_ID, ITEM_ID):
        dtype = candidates.schema[col]
        if dtype != pl.String:
            raise TypeError(f"candidates.{col} must be String, got {dtype}")
        if candidates[col].null_count() > 0:
            raise ValueError(f"candidates.{col} contains nulls")
    if candidates.select([REQUEST_ID, ITEM_ID]).n_unique() != candidates.height:
        raise ValueError("candidates must have unique (request_id, item_id) pairs")


def _sorted_keys(candidates: pl.DataFrame) -> pl.DataFrame:
    return candidates.select([REQUEST_ID, ITEM_ID]).sort(
        [REQUEST_ID, ITEM_ID], maintain_order=True
    )


def constant_scores(candidates: pl.DataFrame, *, value: float = 0.0) -> pl.DataFrame:
    """Постоянная оценка для каждого кандидата."""
    _validate_keys(candidates)
    if not np.isfinite(value):
        raise ValueError(f"constant value must be finite, got {value!r}")
    keys = _sorted_keys(candidates)
    return keys.with_columns(pl.lit(float(value)).alias("score"))


def random_scores(candidates: pl.DataFrame, *, seed: int = 42) -> pl.DataFrame:
    """Случайная оценка; ключи сортируются до генерации для воспроизводимости."""
    _validate_keys(candidates)
    keys = _sorted_keys(candidates)
    rng = np.random.default_rng(seed)
    values = rng.random(keys.height)
    return keys.with_columns(pl.Series("score", values))


def existing_scores(
    candidates: pl.DataFrame, *, score_col: str = "score"
) -> pl.DataFrame:
    """Использовать уже готовую колонку score кандидатов."""
    _validate_keys(candidates)
    if score_col == LABEL:
        raise ValueError("baseline must not read the label column")
    if score_col not in candidates.columns:
        raise ValueError(f"candidates: missing score column '{score_col}'")
    ordered = candidates.sort([REQUEST_ID, ITEM_ID], maintain_order=True)
    return ordered.select(
        [REQUEST_ID, ITEM_ID, pl.col(score_col).alias("score")]
    )


BASELINES = {
    "constant": constant_scores,
    "random": random_scores,
    "existing": existing_scores,
}


def make_baseline(
    name: str,
    candidates: pl.DataFrame,
    *,
    seed: int = 42,
    score_col: str = "score",
) -> pl.DataFrame:
    """Построить оценки baseline по имени."""
    if name not in BASELINES:
        raise ValueError(f"unknown baseline {name!r}; available: {sorted(BASELINES)}")
    if name == "random":
        return random_scores(candidates, seed=seed)
    if name == "existing":
        return existing_scores(candidates, score_col=score_col)
    return constant_scores(candidates)
