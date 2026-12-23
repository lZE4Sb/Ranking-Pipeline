"""Перестановка только головы списка по логитам Cross-Encoder (этап 09b)."""

from __future__ import annotations

import math

import polars as pl

from src.data.contracts import ITEM_ID, REQUEST_ID

BASELINE_COLUMNS = [
    "protocol",
    "split",
    "source",
    REQUEST_ID,
    ITEM_ID,
    "source_rank",
    "source_score",
    "ce_logit",
    "final_rank",
    "was_reranked",
]
RERANK_COLUMNS = [
    "protocol",
    "split",
    "source",
    "depth",
    REQUEST_ID,
    ITEM_ID,
    "source_rank",
    "source_score",
    "ce_logit",
    "final_rank",
    "was_reranked",
]
RERANK_SCHEMA = {
    "protocol": pl.String,
    "split": pl.String,
    "source": pl.String,
    "depth": pl.Int64,
    REQUEST_ID: pl.String,
    ITEM_ID: pl.String,
    "source_rank": pl.Int64,
    "source_score": pl.Float64,
    "ce_logit": pl.Float64,
    "final_rank": pl.Int64,
    "was_reranked": pl.Boolean,
}
BASELINE_SCHEMA = {
    key: value for key, value in RERANK_SCHEMA.items() if key != "depth"
}


def build_baseline(
    source_rows: pl.DataFrame,
    *,
    protocol: str,
    split: str,
    source: str,
    score_lookup: dict[tuple[str, str], float],
) -> pl.DataFrame:
    """Контрольный список без перестановки: final_rank = source_rank."""
    rows = []
    for rid, iid, rank, score in source_rows.select(
        [REQUEST_ID, ITEM_ID, "source_rank", "source_score"]
    ).iter_rows():
        rows.append(
            {
                "protocol": protocol,
                "split": split,
                "source": source,
                REQUEST_ID: str(rid),
                ITEM_ID: str(iid),
                "source_rank": int(rank),
                "source_score": float(score),
                "ce_logit": (
                    float(score_lookup[(str(rid), str(iid))])
                    if (str(rid), str(iid)) in score_lookup
                    else None
                ),
                "final_rank": int(rank),
                "was_reranked": False,
            }
        )
    if not rows:
        return pl.DataFrame(schema=BASELINE_SCHEMA)
    frame = pl.DataFrame(rows, schema=BASELINE_SCHEMA, orient="row")
    _validate_baseline(frame)
    return frame.sort([REQUEST_ID, "final_rank"])


def rerank_prefix(
    source_rows: pl.DataFrame,
    *,
    protocol: str,
    split: str,
    source: str,
    depth: int,
    score_lookup: dict[tuple[str, str], float],
) -> pl.DataFrame:
    """Переставить первые min(depth, L) записей, хвост оставить на месте."""
    if type(depth) is not int or depth <= 0:
        raise ValueError(f"depth must be a positive int, got {depth!r}")
    grouped: dict[str, list[dict]] = {}
    for rid, iid, rank, score in source_rows.select(
        [REQUEST_ID, ITEM_ID, "source_rank", "source_score"]
    ).iter_rows():
        grouped.setdefault(str(rid), []).append(
            {
                REQUEST_ID: str(rid),
                ITEM_ID: str(iid),
                "source_rank": int(rank),
                "source_score": float(score),
            }
        )
    output = []
    for rid in sorted(grouped):
        items = sorted(grouped[rid], key=lambda row: row["source_rank"])
        ranks = [row["source_rank"] for row in items]
        if ranks != list(range(1, len(items) + 1)):
            raise ValueError(f"source_rank must be contiguous 1..L for {rid!r}")
        if len({row[ITEM_ID] for row in items}) != len(items):
            raise ValueError(f"duplicate item_id in source list for {rid!r}")
        head_n = min(depth, len(items))
        head = items[:head_n]
        tail = items[head_n:]
        for row in head:
            key = (rid, row[ITEM_ID])
            if key not in score_lookup:
                raise ValueError(f"missing CE logit for head pair {key}")
            value = float(score_lookup[key])
            if not math.isfinite(value):
                raise ValueError(f"non-finite CE logit for head pair {key}")
            row["ce_logit"] = value
        for row in tail:
            key = (rid, row[ITEM_ID])
            value = score_lookup.get(key)
            row["ce_logit"] = float(value) if value is not None else None
        ranked_head = sorted(
            head,
            key=lambda row: (
                -row["ce_logit"],
                row["source_rank"],
                row[ITEM_ID],
            ),
        )
        final_rows = ranked_head + tail
        for final_rank, row in enumerate(final_rows, start=1):
            output.append(
                {
                    "protocol": protocol,
                    "split": split,
                    "source": source,
                    "depth": int(depth),
                    REQUEST_ID: rid,
                    ITEM_ID: row[ITEM_ID],
                    "source_rank": row["source_rank"],
                    "source_score": row["source_score"],
                    "ce_logit": row["ce_logit"],
                    "final_rank": final_rank,
                    "was_reranked": final_rank <= head_n,
                }
            )
    if not output:
        return pl.DataFrame(schema=RERANK_SCHEMA)
    frame = pl.DataFrame(output, schema=RERANK_SCHEMA, orient="row").sort(
        [REQUEST_ID, "final_rank"]
    )
    validate_reranked(source_rows, frame, depth=depth)
    return frame


def _validate_baseline(frame: pl.DataFrame) -> None:
    for rid, group in _groups(frame):
        ranks = group["final_rank"].to_list()
        if ranks != list(range(1, group.height + 1)):
            raise ValueError(f"baseline final_rank must be contiguous for {rid!r}")
        if group[ITEM_ID].n_unique() != group.height:
            raise ValueError("baseline contains duplicate items")


def _groups(frame: pl.DataFrame):
    if frame.height == 0:
        return
    for (rid,), group in frame.group_by(REQUEST_ID):
        yield rid, group


def validate_reranked(
    source_rows: pl.DataFrame, reranked: pl.DataFrame, *, depth: int
) -> None:
    """Проверить равенство состава, головы и неизменность хвоста."""
    if type(depth) is not int or depth <= 0:
        raise ValueError("depth must be a positive int")
    source_by_request: dict[str, list[tuple[str, int]]] = {}
    for rid, iid, rank in source_rows.select(
        [REQUEST_ID, ITEM_ID, "source_rank"]
    ).iter_rows():
        source_by_request.setdefault(str(rid), []).append((str(iid), int(rank)))
    for rid in source_by_request:
        source_by_request[rid].sort(key=lambda item: item[1])

    reranked_by_request: dict[str, list[dict]] = {}
    for row in reranked.select(
        [REQUEST_ID, ITEM_ID, "source_rank", "final_rank", "was_reranked"]
    ).iter_rows(named=True):
        reranked_by_request.setdefault(str(row[REQUEST_ID]), []).append(row)

    if set(reranked_by_request) != set(source_by_request):
        raise ValueError("rerank changed set of non-empty requests")
    for rid, source_items in source_by_request.items():
        got_rows = sorted(
            reranked_by_request[rid], key=lambda row: int(row["final_rank"])
        )
        if [int(row["final_rank"]) for row in got_rows] != list(
            range(1, len(source_items) + 1)
        ):
            raise ValueError(f"final_rank must be contiguous for {rid!r}")
        got_items = [(str(row[ITEM_ID]), int(row["source_rank"])) for row in got_rows]
        if sorted(got_items) != sorted(source_items):
            raise ValueError(f"rerank changed membership for {rid!r}")
        if len({iid for iid, _ in got_items}) != len(got_items):
            raise ValueError(f"rerank produced duplicate items for {rid!r}")
        head_n = min(depth, len(source_items))
        source_head = sorted(source_items[:head_n])
        got_head = sorted(got_items[:head_n])
        if source_head != got_head:
            raise ValueError(f"rerank changed head composition for {rid!r}")
        source_tail = source_items[head_n:]
        got_tail = got_items[head_n:]
        if source_tail != got_tail:
            raise ValueError(f"rerank changed tail order or positions for {rid!r}")
        flags = [bool(row["was_reranked"]) for row in got_rows]
        if flags != [pos < head_n for pos in range(len(got_rows))]:
            raise ValueError(f"was_reranked flag mismatch for {rid!r}")
