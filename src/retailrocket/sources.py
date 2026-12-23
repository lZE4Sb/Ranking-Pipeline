"""Источники кандидатов 11b: pop, recent_then_pop, novel_only_pop и coview."""

from __future__ import annotations

import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import polars as pl

from src.policies.policy import Restrictions, check_admissibility

CANDIDATE_COLUMNS = [
    "task",
    "request_id",
    "source",
    "protocol",
    "item_id",
    "source_score",
    "source_rank",
    "final_rank",
    "origin",
    "backfilled",
]
CANDIDATE_SCHEMA = {
    "task": pl.String,
    "request_id": pl.String,
    "source": pl.String,
    "protocol": pl.String,
    "item_id": pl.String,
    "source_score": pl.Float64,
    "source_rank": pl.Int64,
    "final_rank": pl.Int64,
    "origin": pl.String,
    "backfilled": pl.Boolean,
}


def _empty_candidates() -> pl.DataFrame:
    return pl.DataFrame(schema=CANDIDATE_SCHEMA)


def build_pop(history: pl.DataFrame) -> tuple[pl.DataFrame, list[str], list[float]]:
    views = history.filter(pl.col("event_type") == "viewed")
    if views.height == 0:
        empty = pl.DataFrame(
            schema={
                "item_id": pl.String,
                "pop_score": pl.Int64,
                "pop_rank": pl.Int64,
            }
        )
        return empty, [], []
    pop = (
        views.group_by("item_id")
        .agg(pl.col("user_id").n_unique().cast(pl.Int64).alias("pop_score"))
        .sort(["pop_score", "item_id"], descending=[True, False])
        .with_columns(
            pl.col("item_id").cum_count().cast(pl.Int64).alias("pop_rank")
        )
        .select(["item_id", "pop_score", "pop_rank"])
    )
    return pop, pop["item_id"].to_list(), pop["pop_score"].to_list()


def build_user_recents(history: pl.DataFrame, requests: pl.DataFrame) -> pl.DataFrame:
    active = requests.select("user_id").unique()
    if history.height == 0 or active.height == 0:
        return pl.DataFrame(
            schema={
                "user_id": pl.String,
                "item_id": pl.String,
                "last_ts": pl.Int64,
                "recent_rank": pl.Int64,
            }
        )
    recents = (
        history.select(["user_id", "item_id", "ts"])
        .join(active, on="user_id", how="semi")
        .group_by(["user_id", "item_id"])
        .agg(pl.col("ts").max().alias("last_ts"))
        .sort(["user_id", "last_ts", "item_id"], descending=[False, True, False])
        .with_columns(
            pl.col("item_id")
            .cum_count()
            .over("user_id")
            .cast(pl.Int64)
            .alias("recent_rank")
        )
    )
    return recents


def build_coview_graph(
    history: pl.DataFrame,
    *,
    max_previous: int = 20,
    window_ms: int = 1_800_000,
) -> dict[str, list[tuple[str, int]]]:
    views = (
        history.filter(pl.col("event_type") == "viewed")
        .select(["user_id", "ts", "item_id"])
        .sort(["user_id", "ts", "item_id"])
    )
    counts: dict[str, Counter] = defaultdict(Counter)
    current_user = None
    recent: deque[tuple[int, str]] = deque(maxlen=max_previous)
    voted: set[tuple[str, str]] = set()

    def flush(votes):
        for anchor, target in votes:
            counts[anchor][target] += 1

    if views.height:
        for user_id, ts, item_id in views.iter_rows():
            if user_id != current_user:
                if current_user is not None:
                    flush(voted)
                current_user = user_id
                recent = deque(maxlen=max_previous)
                voted = set()
            for prev_ts, prev_item in recent:
                if prev_item != item_id and 0 < ts - prev_ts <= window_ms:
                    voted.add((str(prev_item), str(item_id)))
            recent.append((int(ts), str(item_id)))
        flush(voted)
    graph: dict[str, list[tuple[str, int]]] = {}
    for anchor, target_counts in counts.items():
        if not target_counts:
            continue
        ordered = sorted(target_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:100]
        graph[str(anchor)] = [(str(item), int(score)) for item, score in ordered]
    return graph


def build_index(history: pl.DataFrame, requests: pl.DataFrame, params: dict) -> dict:
    t0 = time.perf_counter()
    pop, pop_items, pop_scores = build_pop(history)
    index = {
        "task": params["task"],
        "pop": pop,
        "pop_items": pop_items,
        "pop_scores": pop_scores,
        "list_size": params["list_size"],
        "build_sec": 0.0,
    }
    if params["task"] == "personal":
        recents = build_user_recents(history, requests)
        history_sets: dict[str, set[str]] = defaultdict(set)
        if recents.height:
            for user_id, item_id in recents.select(["user_id", "item_id"]).iter_rows():
                history_sets[str(user_id)].add(str(item_id))
        index["recents"] = recents
        index["history_sets"] = history_sets
    else:
        graph = build_coview_graph(
            history,
            max_previous=params["coview_max_previous"],
            window_ms=params["coview_window_ms"],
        )
        no_neighbors = sum(
            1
            for anchor in requests["anchor_item_id"].to_list()
            if str(anchor) not in graph
        )
        index["graph"] = graph
        index["retrieval_diagnostics"] = {
            "no_neighbors": int(no_neighbors),
            "graph_anchors": len(graph),
        }
    index["build_sec"] = time.perf_counter() - t0
    return index


def _personal_pop_frame(chunk: pl.DataFrame, top: pl.DataFrame, list_size: int, task: str):
    if top.height == 0 or chunk.height == 0:
        return _empty_candidates()
    frame = chunk.select(["request_id"]).join(top, how="cross")
    return frame.select(
        [
            pl.lit(task).alias("task"),
            pl.col("request_id"),
            pl.lit("pop").alias("source"),
            pl.lit("main").alias("protocol"),
            pl.col("item_id"),
            pl.col("pop_score").cast(pl.Float64).alias("source_score"),
            pl.col("pop_rank").cast(pl.Int64).alias("source_rank"),
            pl.col("pop_rank").cast(pl.Int64).alias("final_rank"),
            pl.lit("pop").alias("origin"),
            pl.lit(False).alias("backfilled"),
        ]
    ).sort(["request_id", "final_rank"])


def _personal_recent_frame(
    chunk: pl.DataFrame,
    recents: pl.DataFrame,
    top: pl.DataFrame,
    list_size: int,
    task: str,
):
    schema_with_order = {
        **CANDIDATE_SCHEMA,
        "_origin_order": pl.Int64,
        "_rank": pl.Int64,
    }
    if chunk.height == 0:
        return _empty_candidates()
    if recents.height:
        prefix = (
            chunk.select(["request_id", "user_id"])
            .join(recents, on="user_id", how="inner")
            .filter(pl.col("recent_rank") <= list_size)
            .select(
                [
                    pl.lit(task).alias("task"),
                    pl.col("request_id"),
                    pl.lit("recent_then_pop").alias("source"),
                    pl.lit("main").alias("protocol"),
                    pl.col("item_id"),
                    pl.col("last_ts").cast(pl.Float64).alias("source_score"),
                    pl.col("recent_rank").cast(pl.Int64).alias("source_rank"),
                    pl.lit(0, dtype=pl.Int64).alias("final_rank"),
                    pl.lit("recent").alias("origin"),
                    pl.lit(False).alias("backfilled"),
                    pl.lit(0, dtype=pl.Int64).alias("_origin_order"),
                    pl.col("recent_rank").cast(pl.Int64).alias("_rank"),
                ]
            )
        )
    else:
        prefix = pl.DataFrame(schema=schema_with_order)
    if top.height:
        backfill = (
            chunk.select(["request_id"])
            .join(top, how="cross")
            .join(
                prefix.select(["request_id", "item_id"]),
                on=["request_id", "item_id"],
                how="anti",
            )
            .select(
                [
                    pl.lit(task).alias("task"),
                    pl.col("request_id"),
                    pl.lit("recent_then_pop").alias("source"),
                    pl.lit("main").alias("protocol"),
                    pl.col("item_id"),
                    pl.col("pop_score").cast(pl.Float64).alias("source_score"),
                    pl.col("pop_rank").cast(pl.Int64).alias("source_rank"),
                    pl.lit(0, dtype=pl.Int64).alias("final_rank"),
                    pl.lit("pop_backfill").alias("origin"),
                    pl.lit(True).alias("backfilled"),
                    pl.lit(1, dtype=pl.Int64).alias("_origin_order"),
                    pl.col("pop_rank").cast(pl.Int64).alias("_rank"),
                ]
            )
        )
    else:
        backfill = pl.DataFrame(schema=schema_with_order)
    combined = pl.concat([prefix, backfill], how="vertical")
    if combined.height == 0:
        return _empty_candidates()
    combined = (
        combined.sort(["request_id", "_origin_order", "_rank"])
        .with_columns(
            pl.col("item_id").cum_count().over("request_id").cast(pl.Int64).alias("final_rank")
        )
        .filter(pl.col("final_rank") <= list_size)
        .with_columns(pl.col("final_rank").alias("source_rank"))
        .select(CANDIDATE_COLUMNS)
        .sort(["request_id", "final_rank"])
    )
    return combined


def _personal_novel_frame(
    chunk: pl.DataFrame,
    pop_items: list[str],
    pop_scores: list[int],
    history_sets: dict[str, set[str]],
    list_size: int,
    task: str,
) -> pl.DataFrame:
    if pop_items == [] or chunk.height == 0:
        return _empty_candidates()
    cols = {name: [] for name in CANDIDATE_COLUMNS}
    for rid, user_id in chunk.select(["request_id", "user_id"]).iter_rows():
        seen = history_sets.get(str(user_id), set())
        count = 0
        for item_id, score in zip(pop_items, pop_scores):
            if item_id in seen:
                continue
            count += 1
            cols["task"].append(task)
            cols["request_id"].append(rid)
            cols["source"].append("novel_only_pop")
            cols["protocol"].append("novel")
            cols["item_id"].append(item_id)
            cols["source_score"].append(float(score))
            cols["source_rank"].append(count)
            cols["final_rank"].append(count)
            cols["origin"].append("pop_filtered")
            cols["backfilled"].append(False)
            if count >= list_size:
                break
    if not cols["request_id"]:
        return _empty_candidates()
    return (
        pl.DataFrame(cols, schema=CANDIDATE_SCHEMA, orient="row")
        .sort(["request_id", "final_rank"])
    )


def _item_source_frame(
    chunk: pl.DataFrame,
    source: str,
    index: dict,
    list_size: int,
    *,
    restrictions: Restrictions,
) -> pl.DataFrame:
    pop_items = index["pop_items"]
    pop_scores = index["pop_scores"]
    graph = index["graph"]
    task = "item"
    cols = {name: [] for name in CANDIDATE_COLUMNS}
    for rid, anchor in chunk.select(["request_id", "anchor_item_id"]).iter_rows():
        rid = str(rid)
        anchor = str(anchor)
        source_items = {rid: {anchor}}
        prefix = []
        if source in ("coview_only", "coview_then_pop"):
            for item_id, votes in graph.get(anchor, []):
                decision = check_admissibility(
                    rid,
                    item_id,
                    restrictions,
                    source_items=source_items,
                )
                if not decision.allowed:
                    continue
                prefix.append((item_id, float(votes), source))
                if len(prefix) >= list_size:
                    break
        rows = list(prefix)
        if source == "pop":
            rows = []
            for item_id, score in zip(pop_items, pop_scores):
                decision = check_admissibility(
                    rid, item_id, restrictions, source_items=source_items
                )
                if not decision.allowed:
                    continue
                rows.append((item_id, float(score), "pop"))
                if len(rows) >= list_size:
                    break
        elif source == "coview_then_pop" and len(rows) < list_size:
            selected = {item for item, _, _ in rows}
            for item_id, score in zip(pop_items, pop_scores):
                if len(rows) >= list_size:
                    break
                if item_id in selected:
                    continue
                decision = check_admissibility(
                    rid, item_id, restrictions, source_items=source_items
                )
                if not decision.allowed:
                    continue
                rows.append((item_id, float(score), "pop_backfill"))
                selected.add(item_id)
        for rank, (item_id, score, origin) in enumerate(rows, start=1):
            cols["task"].append(task)
            cols["request_id"].append(rid)
            cols["source"].append(source)
            cols["protocol"].append("main")
            cols["item_id"].append(item_id)
            cols["source_score"].append(score)
            cols["source_rank"].append(rank)
            cols["final_rank"].append(rank)
            cols["origin"].append(origin)
            cols["backfilled"].append(origin == "pop_backfill")
    if not cols["request_id"]:
        return _empty_candidates()
    return pl.DataFrame(cols, schema=CANDIDATE_SCHEMA, orient="row").sort(
        ["request_id", "final_rank"]
    )


def generate_chunk(
    chunk: pl.DataFrame,
    index: dict,
    *,
    sources: list[str],
    list_size: int,
) -> pl.DataFrame:
    task = index["task"]
    frames = []
    if task == "personal":
        top = index["pop"].head(list_size)
        for source in sources:
            if source == "pop":
                frames.append(_personal_pop_frame(chunk, top, list_size, task))
            elif source == "recent_then_pop":
                frames.append(
                    _personal_recent_frame(
                        chunk,
                        index["recents"],
                        top,
                        list_size,
                        task,
                    )
                )
            elif source == "novel_only_pop":
                frames.append(
                    _personal_novel_frame(
                        chunk,
                        index["pop_items"],
                        index["pop_scores"],
                        index["history_sets"],
                        list_size,
                        task,
                    )
                )
            else:
                raise ValueError(f"unsupported personal source {source!r}")
    else:
        restrictions = Restrictions(source_item_exclusion_enabled=True)
        for source in sources:
            if source not in ("pop", "coview_only", "coview_then_pop"):
                raise ValueError(f"unsupported item source {source!r}")
            frames.append(
                _item_source_frame(
                    chunk,
                    source,
                    index,
                    list_size,
                    restrictions=restrictions,
                )
            )
    frames = [frame for frame in frames if frame.height or frame.columns]
    if not frames:
        return _empty_candidates()
    return pl.concat(frames, how="vertical")


def _combine_parts(parts: list[Path], output_path: Path) -> None:
    if not parts:
        _empty_candidates().write_parquet(output_path)
        return
    scans = [pl.scan_parquet(path) for path in parts]
    try:
        pl.concat(scans, how="vertical").sink_parquet(output_path)
    except Exception:
        pl.concat([pl.read_parquet(path) for path in parts], how="vertical").write_parquet(
            output_path
        )
