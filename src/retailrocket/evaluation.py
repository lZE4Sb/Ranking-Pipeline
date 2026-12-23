"""Временной протокол оценки RetailRocket поверх src/metrics.py (11b)."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.metrics import mrr_at_k, recall_at_k

PER_REQUEST_COLUMNS = [
    "task",
    "source",
    "protocol",
    "metric",
    "k",
    "min_label",
    REQUEST_ID,
    "value",
    "status",
]


def _chunks(ids: list[str], chunk_size: int) -> list[list[str]]:
    return [ids[i : i + chunk_size] for i in range(0, len(ids), chunk_size)]


def _aggregate_metric(
    per_rows: list[dict], *, metric: str, k: int
) -> tuple[float | None, int, int, dict[str, int]]:
    rows = [r for r in per_rows if r["metric"] == metric and int(r["k"]) == k]
    vals = [float(r["value"]) for r in rows if r["value"] is not None]
    exclusions: dict[str, int] = {}
    for row in rows:
        if row["status"] != "scored":
            exclusions[row["status"]] = exclusions.get(row["status"], 0) + 1
    value = sum(vals) / len(vals) if vals else None
    return value, len(rows), len(vals), exclusions


def evaluate_source(
    ids: list[str],
    candidates: pl.DataFrame,
    goals: pl.DataFrame,
    catalog_size: int,
    *,
    task: str,
    source: str,
    protocol: str,
    ks: list[int],
    min_label: int,
    list_size: int,
    chunk_size: int,
) -> tuple[dict, pl.DataFrame]:
    """Посчитать recall/mrr через src/metrics.py по чанкам и агрегировать
    объединённый per_request, а не средние по чанкам."""
    if candidates.height:
        predictions = candidates.select(
            [
                REQUEST_ID,
                ITEM_ID,
                (-pl.col("final_rank").cast(pl.Float64)).alias("score"),
            ]
        )
    else:
        predictions = pl.DataFrame(
            schema={REQUEST_ID: pl.String, ITEM_ID: pl.String, "score": pl.Float64}
        )
    goals_labeled = goals.select([REQUEST_ID, ITEM_ID, LABEL])
    goal_pairs = (
        goals_labeled.select([REQUEST_ID, ITEM_ID]).unique().sort([REQUEST_ID, ITEM_ID])
    )
    per_rows: list[dict] = []
    chunks = _chunks(ids, chunk_size)
    chunk_map = pl.DataFrame(
        {
            REQUEST_ID: [rid for chunk in chunks for rid in chunk],
            "_chunk": [idx for idx, chunk in enumerate(chunks) for _ in chunk],
        },
        schema={REQUEST_ID: pl.String, "_chunk": pl.Int64},
    )
    if predictions.height and chunk_map.height:
        pred_joined = predictions.join(chunk_map, on=REQUEST_ID, how="inner").sort(
            "_chunk"
        )
        counts = (
            pred_joined.group_by("_chunk").len().sort("_chunk").to_dicts()
        )
        offsets = {}
        pos = 0
        for row in counts:
            offsets[int(row["_chunk"])] = (pos, int(row["len"]))
            pos += int(row["len"])
    else:
        pred_joined = None
        offsets = {}
    for idx, chunk in enumerate(chunks):
        if offsets:
            offset, length = offsets.get(idx, (0, 0))
            pred_chunk = (
                pred_joined.slice(offset, length).drop("_chunk")
                if length
                else predictions.head(0)
            )
        else:
            pred_chunk = predictions.head(0)
        if goals_labeled.height:
            judg_chunk = goals_labeled.filter(pl.col(REQUEST_ID).is_in(chunk))
        else:
            judg_chunk = goals_labeled.head(0)
        for k in ks:
            res = recall_at_k(
                chunk,
                pred_chunk,
                judg_chunk,
                k,
                min_label=min_label,
            )
            for rid, value, status in res.per_request.select(
                [REQUEST_ID, "value", "status"]
            ).iter_rows():
                per_rows.append(
                    {
                        "task": task,
                        "source": source,
                        "protocol": protocol,
                        "metric": "recall",
                        "k": int(k),
                        "min_label": int(min_label),
                        REQUEST_ID: rid,
                        "value": value,
                        "status": status,
                    }
                )
        res_mrr = mrr_at_k(
            chunk,
            pred_chunk,
            judg_chunk,
            10,
            min_label=min_label,
        )
        for rid, value, status in res_mrr.per_request.select(
            [REQUEST_ID, "value", "status"]
        ).iter_rows():
            per_rows.append(
                {
                    "task": task,
                    "source": source,
                    "protocol": protocol,
                    "metric": "mrr",
                    "k": 10,
                    "min_label": int(min_label),
                    REQUEST_ID: rid,
                    "value": value,
                    "status": status,
                }
            )
    per_request = (
        pl.DataFrame(per_rows, schema={
            "task": pl.String,
            "source": pl.String,
            "protocol": pl.String,
            "metric": pl.String,
            "k": pl.Int64,
            "min_label": pl.Int64,
            REQUEST_ID: pl.String,
            "value": pl.Float64,
            "status": pl.String,
        })
        if per_rows
        else pl.DataFrame(
            schema={
                "task": pl.String,
                "source": pl.String,
                "protocol": pl.String,
                "metric": pl.String,
                "k": pl.Int64,
                "min_label": pl.Int64,
                REQUEST_ID: pl.String,
                "value": pl.Float64,
                "status": pl.String,
            }
        )
    )

    n_requests = len(ids)
    metrics = {}
    for k in ks:
        value, n_total, n_scored, exclusions = _aggregate_metric(
            per_rows, metric="recall", k=k
        )
        metrics[f"recall_{k}"] = value
        if k == 10:
            metrics["n_recall10_total"] = n_total
            metrics["n_recall10_scored"] = n_scored
            metrics["exclusions_recall10"] = exclusions
        if k == 100:
            metrics["n_recall100_total"] = n_total
            metrics["n_recall100_scored"] = n_scored
            metrics["exclusions_recall100"] = exclusions
    mrr_value, n_mrr_total, n_mrr_scored, mrr_excl = _aggregate_metric(
        per_rows, metric="mrr", k=10
    )
    metrics["mrr_10"] = mrr_value

    # Диагностика по сохранённым выдачам и целям.
    ids_frame = pl.DataFrame({REQUEST_ID: ids}, schema={REQUEST_ID: pl.String})
    if candidates.height:
        counts = candidates.group_by(REQUEST_ID).len().rename({"len": "returned"})
        per_req_counts = ids_frame.join(counts, on=REQUEST_ID, how="left").with_columns(
            pl.col("returned").fill_null(0).cast(pl.Int64)
        )
    else:
        per_req_counts = ids_frame.with_columns(pl.lit(0, dtype=pl.Int64).alias("returned"))
    n_empty = int(per_req_counts.filter(pl.col("returned") == 0).height)
    n_underfilled = int(per_req_counts.filter(pl.col("returned") < list_size).height)
    underfilled_slots = int(
        per_req_counts.select(
            pl.max_horizontal(pl.lit(list_size) - pl.col("returned"), pl.lit(0)).sum()
        ).item()
    )
    returned_total = int(candidates.height)
    unique_items = int(candidates[ITEM_ID].n_unique()) if candidates.height else 0
    catalog_coverage = unique_items / catalog_size if catalog_size else None
    backfilled_rows = (
        int(candidates.filter(pl.col("backfilled")).height) if candidates.height else 0
    )
    backfilled_queries = (
        int(candidates.filter(pl.col("backfilled"))[REQUEST_ID].n_unique())
        if candidates.height
        else 0
    )
    backfill_share = backfilled_rows / returned_total if returned_total else 0.0

    goals_for_ids = goal_pairs.filter(pl.col(REQUEST_ID).is_in(ids))
    n_targets = int(goals_for_ids.height)
    n_scored_goals = int(goals_for_ids[REQUEST_ID].n_unique()) if goals_for_ids.height else 0
    n_no_target = n_requests - n_scored_goals
    metrics.update(
        {
            f"n_requests": n_requests,
            "n_scored": n_scored_goals,
            "n_no_target": n_no_target,
            "n_targets": n_targets,
            "n_underfilled": n_underfilled,
            "n_empty_outputs": n_empty,
            "underfilled_slots": underfilled_slots,
            "returned_slots": returned_total,
            "unique_items_returned": unique_items,
            "catalog_coverage": catalog_coverage,
            "backfilled_slots": backfilled_rows,
            "backfill_queries": backfilled_queries,
            "backfill_share": backfill_share,
            "target_share": n_scored_goals / n_requests if n_requests else None,
            "n_recall": n_scored_goals,
            "n_mrr": n_scored_goals,
        }
    )
    return metrics, per_request


def add_goal_diagnostics(
    metrics: dict,
    *,
    candidates: pl.DataFrame,
    goals: pl.DataFrame,
    catalog_ids: set[str],
) -> dict:
    """Достижимость целей и попадания в top-10/top-100."""
    if goals.height:
        goals_unique = goals.select([REQUEST_ID, ITEM_ID]).unique()
        n_targets = int(goals_unique.height)
        unreachable = goals_unique.filter(
            ~pl.col(ITEM_ID).is_in(list(catalog_ids))
        ).height
        if candidates.height:
            hits = goals_unique.join(
                candidates.select([REQUEST_ID, ITEM_ID, "final_rank"]),
                on=[REQUEST_ID, ITEM_ID],
                how="inner",
            )
            n_hit10 = int(
                hits.filter(pl.col("final_rank") <= 10)[REQUEST_ID].n_unique()
            )
            n_hit100 = int(
                hits.filter(pl.col("final_rank") <= 100)[REQUEST_ID].n_unique()
            )
        else:
            n_hit10 = n_hit100 = 0
    else:
        n_targets = unreachable = n_hit10 = n_hit100 = 0
    metrics.update(
        {
            "n_targets": n_targets,
            "n_unreachable": int(unreachable),
            "n_hit10": int(n_hit10),
            "n_hit100": int(n_hit100),
        }
    )
    return metrics
