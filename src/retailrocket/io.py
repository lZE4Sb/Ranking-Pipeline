"""Общие загрузка, проверка и нормализация событий RetailRocket."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
PINNED_EVENTS_SHA256 = (
    "3745aa83238b1e6d44d8fda209807899f420084398f94ddf745f3cbcfecbf9e7"
)
RAW_EVENTS = ("view", "addtocart", "transaction")
EVENT_TO_TYPE = {
    "view": "viewed",
    "addtocart": "addtocart",
    "transaction": "purchased",
}
TYPE_TO_RAW = {value: key for key, value in EVENT_TO_TYPE.items()}
TARGET_LABEL = {"viewed": 1, "addtocart": 2, "purchased": 3}
TRAIN_CUTOFFS_UTC = tuple(datetime(2015, 8, day, tzinfo=timezone.utc) for day in (3, 10, 17))
VALIDATION_CUTOFF_UTC = datetime(2015, 8, 24, tzinfo=timezone.utc)
TEST_CUTOFF_UTC = datetime(2015, 9, 7, tzinfo=timezone.utc)


def parse_cutoff(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("cutoff_utc must be a non-empty ISO-8601 string")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"invalid cutoff_utc: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("cutoff_utc must be explicitly UTC")
    if (parsed.hour, parsed.minute, parsed.second, parsed.microsecond) != (0, 0, 0, 0):
        raise ValueError("cutoff_utc must be at 00:00 UTC")
    parsed = parsed.astimezone(timezone.utc)
    if parsed >= TEST_CUTOFF_UTC:
        raise ValueError("cutoff_utc is reserved for test or later; test stays closed")
    return parsed


def cutoff_ms(parsed: datetime) -> int:
    return int(parsed.timestamp() * 1000)


def iso_utc(ms: int) -> str:
    return (
        datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_events_slice(
    raw_path: str | Path,
    *,
    start_ms: int,
    end_ms: int,
    source_mode: str,
    pinned_sha256: str | None,
    local_identity: str | None,
) -> tuple[pl.DataFrame, dict]:
    """Проверить сырой CSV, взять [start_ms, end_ms) и нормализовать события."""
    if end_ms > cutoff_ms(TEST_CUTOFF_UTC):
        raise ValueError("requested horizon overlaps the reserved test period")
    if start_ms >= end_ms:
        raise ValueError("empty or inverted time window")
    path = Path(raw_path)
    if not path.is_file():
        raise FileNotFoundError(f"events file not found: {path}")
    actual_sha = file_sha256(path)
    if source_mode == "pinned":
        expected = pinned_sha256 or PINNED_EVENTS_SHA256
        if expected != PINNED_EVENTS_SHA256:
            raise ValueError("pinned_sha256 must match RetailRocket; use local for other files")
        if actual_sha != expected:
            raise ValueError(
                f"events.csv SHA-256 mismatch: {actual_sha} != {expected}"
            )
        identity = {"mode": "pinned", "expected_sha256": expected, "sha256": actual_sha}
    elif source_mode == "local":
        if not isinstance(local_identity, str) or not local_identity.strip():
            raise ValueError("local_identity is required for source_mode=local")
        identity = {
            "mode": "local",
            "local_identity": local_identity,
            "sha256": actual_sha,
        }
    else:
        raise ValueError("source_mode must be pinned or local")

    # Проверка полноты доступного временного диапазона до чтения среза.
    ts_lf = pl.scan_csv(
        path, schema_overrides={"timestamp": pl.Int64}
    ).select(pl.col("timestamp"))
    stats = ts_lf.select(
        pl.col("timestamp").min().alias("min_ts"),
        pl.col("timestamp").max().alias("max_ts"),
        pl.col("timestamp").null_count().alias("null_ts"),
    ).collect().row(0, named=True)
    if stats["null_ts"]:
        raise ValueError("events.csv contains null timestamps")
    if stats["min_ts"] is None or stats["min_ts"] > start_ms:
        raise ValueError("events file does not cover the history window")
    if stats["max_ts"] is None or stats["max_ts"] < end_ms:
        raise ValueError("events file does not cover the required horizon")

    frame = (
        pl.scan_csv(
            path,
            schema_overrides={
                "visitorid": pl.String,
                "itemid": pl.String,
                "timestamp": pl.Int64,
            },
        )
        .filter((pl.col("timestamp") >= start_ms) & (pl.col("timestamp") < end_ms))
        .select(["visitorid", "timestamp", "event", "itemid"])
        .collect()
    )
    if frame.null_count().to_numpy().sum():
        raise ValueError("events slice contains nulls")
    if frame["visitorid"].str.strip_chars().eq("").any() or frame[
        "itemid"
    ].str.strip_chars().eq("").any():
        raise ValueError("events slice contains empty user/item ids")
    if not frame.schema["timestamp"].is_integer():
        raise TypeError("timestamp must be Int64")
    unknown = set(frame["event"].unique().to_list()) - set(RAW_EVENTS)
    if unknown:
        raise ValueError(f"unknown event types: {sorted(unknown)}")
    before = frame.height
    normalized = (
        frame.rename(
            {
                "visitorid": "user_id",
                "itemid": "item_id",
                "timestamp": "ts",
            }
        )
        .with_columns(pl.col("event").replace(EVENT_TO_TYPE).alias("event_type"))
        .select(["user_id", "item_id", "event_type", "ts"])
        .unique(subset=["user_id", "ts", "item_id", "event_type"], keep="first")
        .sort(["user_id", "ts", "item_id", "event_type"])
    )
    if normalized.null_count().to_numpy().sum():
        raise ValueError("normalized events contain nulls")
    meta = {
        "raw_path": str(path),
        "data_identity": identity,
        "min_ts": int(stats["min_ts"]),
        "max_ts": int(stats["max_ts"]),
        "window_start_ms": int(start_ms),
        "window_end_ms": int(end_ms),
        "rows_in_slice": int(before),
        "rows_after_dedup": int(normalized.height),
        "dropped_duplicates": int(before - normalized.height),
        "fields_used": ["visitorid", "timestamp", "event", "itemid"],
        "transactionid_used": False,
    }
    return normalized, meta
