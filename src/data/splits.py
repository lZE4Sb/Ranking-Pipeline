"""Детерминированные разбиения на уровне запросов с сохранением групп."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import polars as pl

REQUEST_ID = "request_id"
GROUP_KEY = "group_key"
SPLIT = "split"

SPLIT_NAMES = ("train", "validation", "test")


def _group_keys(requests: pl.DataFrame, group_column: str | None) -> pl.DataFrame:
    if group_column is None:
        return requests.select(
            pl.col(REQUEST_ID).alias(REQUEST_ID),
            pl.col(REQUEST_ID).alias(GROUP_KEY),
        )
    if group_column not in requests.columns:
        raise ValueError(f"requests: missing group column '{group_column}'")
    dtype = requests.schema[group_column]
    if dtype != pl.String:
        raise TypeError(f"requests.{group_column} must be String, got {dtype}")
    values = requests[group_column]
    if values.null_count() > 0:
        raise ValueError(f"requests.{group_column} contains nulls")
    normalized = values.str.strip_chars().str.to_lowercase()
    if (normalized == "").any():
        raise ValueError(f"requests.{group_column} contains blank values")
    return requests.select(REQUEST_ID, normalized.alias(GROUP_KEY))


def _allocate_counts(n: int, fractions: dict[str, float]) -> dict[str, int]:
    active = [name for name in SPLIT_NAMES if fractions[name] > 0]
    counts = {name: 0 for name in SPLIT_NAMES}
    remaining = n
    for pos, name in enumerate(active):
        if pos == len(active) - 1:
            counts[name] = remaining
        else:
            later = len(active) - pos - 1
            count = max(1, round(n * fractions[name]))
            count = min(count, remaining - later)
            counts[name] = count
            remaining -= count
    return counts


def select_debug_groups(
    requests: pl.DataFrame,
    base_splits: pl.DataFrame,
    *,
    seed: int,
    debug_fraction: float = 0.1,
    group_column: str | None = "query_text",
) -> pl.DataFrame:
    """Оставить в каждом сплите целые группы по debug_fraction."""
    if not math.isfinite(debug_fraction) or not 0 < debug_fraction <= 1:
        raise ValueError(f"debug_fraction must be in (0, 1], got {debug_fraction}")
    if REQUEST_ID not in requests.columns:
        raise ValueError("requests: missing required column 'request_id'")
    if REQUEST_ID not in base_splits.columns or SPLIT not in base_splits.columns:
        raise ValueError("base_splits must contain columns 'request_id' and 'split'")
    if base_splits[REQUEST_ID].n_unique() != base_splits.height:
        raise ValueError("base_splits.request_id must be unique")

    keyed = _group_keys(requests, group_column)
    merged = keyed.join(
        base_splits.select([REQUEST_ID, SPLIT]), on=REQUEST_ID, how="left"
    )
    if merged[SPLIT].null_count() > 0:
        raise ValueError("base_splits does not cover all requests")

    debug_rng = np.random.default_rng(seed + 1)
    kept_keys: list[str] = []
    for name in SPLIT_NAMES:
        groups = sorted(
            merged.filter(pl.col(SPLIT) == name)[GROUP_KEY].unique().to_list()
        )
        if not groups:
            continue
        keep = min(len(groups), max(1, round(len(groups) * debug_fraction)))
        order = debug_rng.permutation(len(groups))
        kept_keys.extend(groups[i] for i in order[:keep])
    kept = set(kept_keys)
    return merged.filter(pl.col(GROUP_KEY).is_in(sorted(kept))).select(
        [REQUEST_ID, SPLIT]
    )


def splits_checksum(splits: pl.DataFrame) -> str:
    """Контрольная сумма упорядоченного соответствия request_id -> split."""
    ordered = splits.select([REQUEST_ID, SPLIT]).sort(REQUEST_ID)
    lines = [f"{rid}\t{split}" for rid, split in ordered.iter_rows()]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def validate_request_splits(requests: pl.DataFrame, splits: pl.DataFrame) -> None:
    """Общая проверка карты разбиения: уникальность, null, точное совпадение ID."""
    if REQUEST_ID not in requests.columns:
        raise ValueError("requests: missing required column 'request_id'")
    missing_cols = [c for c in (REQUEST_ID, SPLIT) if c not in splits.columns]
    if missing_cols:
        raise ValueError(f"splits: missing required columns {missing_cols}")
    if splits[REQUEST_ID].null_count() or splits[SPLIT].null_count():
        raise ValueError("splits contain nulls")
    if splits[REQUEST_ID].n_unique() != splits.height:
        raise ValueError("splits.request_id must be unique")
    request_ids = set(requests[REQUEST_ID].to_list())
    split_ids = set(splits[REQUEST_ID].to_list())
    if request_ids != split_ids:
        missing = sorted(request_ids - split_ids)
        extra = sorted(split_ids - request_ids)
        raise ValueError(
            f"splits do not match requests ids: missing={missing[:5]}, extra={extra[:5]}"
        )
    if not set(splits[SPLIT].unique().to_list()).issubset(set(SPLIT_NAMES)):
        raise ValueError("splits contain unknown split names")


def validate_split_groups(
    requests: pl.DataFrame,
    splits: pl.DataFrame,
    *,
    group_column: str | None = "query_text",
) -> None:
    """Проверить карту разбиения и отсутствие разрыва групп между сплитами."""
    validate_request_splits(requests, splits)
    keyed = _group_keys(requests, group_column)
    merged = keyed.join(splits.select([REQUEST_ID, SPLIT]), on=REQUEST_ID, how="inner")
    if merged.height != requests.height:
        raise ValueError("splits do not cover all requests exactly once")
    broken = (
        merged.group_by(GROUP_KEY)
        .agg(pl.col(SPLIT).n_unique().alias("n_splits"))
        .filter(pl.col("n_splits") > 1)
    )
    if broken.height:
        raise ValueError("groups are split across multiple splits")


def assign_splits(
    requests: pl.DataFrame,
    *,
    seed: int,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    group_column: str | None = "query_text",
    debug: bool = False,
    debug_fraction: float = 0.1,
) -> pl.DataFrame:
    """Назначить каждый запрос в train/validation/test, не разрывая группы."""
    if REQUEST_ID not in requests.columns:
        raise ValueError("requests: missing required column 'request_id'")
    if requests[REQUEST_ID].n_unique() != requests.height:
        raise ValueError("requests.request_id must be unique")
    if not math.isfinite(debug_fraction) or not 0 < debug_fraction <= 1:
        raise ValueError(f"debug_fraction must be in (0, 1], got {debug_fraction}")

    fractions = {
        "train": float(train_fraction),
        "validation": float(validation_fraction),
        "test": float(test_fraction),
    }
    if any(not math.isfinite(f) for f in fractions.values()):
        raise ValueError("split fractions must be finite")
    if any(f < 0 for f in fractions.values()):
        raise ValueError("split fractions must be non-negative")
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError(f"split fractions must sum to 1, got {sum(fractions.values())}")

    keyed = _group_keys(requests, group_column)
    keys = sorted(keyed[GROUP_KEY].unique().to_list())
    n_groups = len(keys)
    n_active = sum(1 for f in fractions.values() if f > 0)
    if n_groups < n_active:
        raise ValueError(
            f"not enough groups for the requested split: {n_groups} groups, "
            f"need at least {n_active}"
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_groups)
    shuffled_keys = [keys[i] for i in order]

    counts = _allocate_counts(n_groups, fractions)
    split_column = (
        ["train"] * counts["train"]
        + ["validation"] * counts["validation"]
        + ["test"] * counts["test"]
    )
    key_split = pl.DataFrame({GROUP_KEY: shuffled_keys, SPLIT: split_column})
    result = keyed.join(key_split, on=GROUP_KEY, how="left").select([REQUEST_ID, SPLIT])

    if debug:
        result = select_debug_groups(
            requests,
            result,
            seed=seed,
            debug_fraction=debug_fraction,
            group_column=group_column,
        )

    return result


def attach_split(table: pl.DataFrame, request_splits: pl.DataFrame) -> pl.DataFrame:
    """Присоединить ``request_id -> split`` к таблице; запросы вне split отбрасываются."""
    if REQUEST_ID not in table.columns:
        raise ValueError("table: missing required column 'request_id'")
    if SPLIT in table.columns:
        raise ValueError("table already contains a split column")
    if request_splits[REQUEST_ID].n_unique() != request_splits.height:
        raise ValueError("request_splits.request_id must be unique")
    return table.join(request_splits, on=REQUEST_ID, how="inner")
