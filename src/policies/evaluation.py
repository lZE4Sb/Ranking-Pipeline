"""Оценка политик 10b: Relevance@10, ILD, повторы, покрытие и bootstrap."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from statistics import fmean

import numpy as np
import polars as pl

from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.metrics import evaluate_protocol
from src.rerank.evaluation import paired_bootstrap

PROTOCOL = "full_catalog"
RELEVANCE_METRICS = ("recall", "mrr", "judged")
HARD_REASONS = {
    "unavailable",
    "unknown_status",
    "forbidden_pair",
    "source_item",
}


def _is_hard_reason(reason: str) -> bool:
    return reason in HARD_REASONS or reason.startswith("history_")


def _predictions(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.select(
        [
            REQUEST_ID,
            ITEM_ID,
            (-pl.col("final_rank").cast(pl.Float64)).alias("score"),
        ]
    )


def evaluate_relevance(
    ids: list[str],
    judgments: pl.DataFrame,
    lists: pl.DataFrame,
    cfg_metrics,
    *,
    split: str,
) -> tuple[list[dict], pl.DataFrame]:
    records: list[dict] = []
    per_frames: list[pl.DataFrame] = []
    min_label = int(cfg_metrics.min_label)
    for (source, policy), frame in lists.group_by(["source", "policy"], maintain_order=True):
        result = evaluate_protocol(
            PROTOCOL,
            ids,
            _predictions(frame),
            judgments,
            k=10,
            min_label=min_label,
            metrics=list(RELEVANCE_METRICS),
        )
        for metric_res in result.values():
            records.append(
                {
                    "split": split,
                    "protocol": PROTOCOL,
                    "source": source,
                    "policy": policy,
                    "metric": metric_res.metric,
                    "k": metric_res.k,
                    "min_label": metric_res.min_label,
                    "value": metric_res.value,
                    "n_total": metric_res.n_total,
                    "n_scored": metric_res.n_scored,
                    "exclusions": metric_res.exclusions,
                    "diagnostics": metric_res.diagnostics,
                }
            )
            per_frames.append(
                metric_res.per_request.select([REQUEST_ID, "value", "status"])
                .with_columns(
                    pl.lit(split).alias("split"),
                    pl.lit(PROTOCOL).alias("protocol"),
                    pl.lit(source).alias("source"),
                    pl.lit(policy).alias("policy"),
                    pl.lit(metric_res.metric).alias("metric"),
                    pl.lit(metric_res.k).cast(pl.Int64).alias("k"),
                    pl.lit(metric_res.min_label).cast(pl.Int64).alias("min_label"),
                )
            )
    if per_frames:
        per_request = pl.concat(per_frames, how="vertical")
    else:
        per_request = pl.DataFrame()
    return records, per_request


def records_table(records: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "split": r["split"],
                "protocol": r["protocol"],
                "source": r["source"],
                "policy": r["policy"],
                "metric": r["metric"],
                "k": r["k"],
                "min_label": r["min_label"],
                "value": r["value"],
                "n_total": r["n_total"],
                "n_scored": r["n_scored"],
                "exclusions_json": json.dumps(r["exclusions"], ensure_ascii=False),
                "diagnostics_json": json.dumps(r["diagnostics"], ensure_ascii=False),
            }
            for r in records
        ]
    )


def _normalized_vectors(vectors: dict, items: set[str]) -> dict:
    import numpy as np

    out = {}
    for item_id in items:
        if item_id not in vectors:
            raise ValueError(f"missing vector for item {item_id!r}")
        vec = np.asarray(vectors[item_id], dtype=np.float64)
        if vec.ndim != 1 or not np.isfinite(vec).all():
            raise ValueError(f"invalid vector for item {item_id!r}")
        norm = float(np.linalg.norm(vec))
        if norm <= 0 or not math.isfinite(norm):
            raise ValueError(f"zero or non-finite vector norm for item {item_id!r}")
        out[item_id] = vec / norm
    return out


def evaluate_diversity(
    ids: list[str],
    lists: pl.DataFrame,
    *,
    split: str,
    top_k: int,
    titles: dict[str, str],
    classes: dict[str, str],
    vectors: dict,
    catalog_size: int,
    reasons: pl.DataFrame | None = None,
    judgments: pl.DataFrame | None = None,
) -> tuple[list[dict], pl.DataFrame]:
    per_rows: list[dict] = []
    summary_rows: list[dict] = []
    normalized = {}
    needed = set(lists[ITEM_ID].to_list()) if lists.height else set()
    normalized = _normalized_vectors(vectors, needed) if needed else {}

    hard_exact_blocked: dict[tuple[str, str, str], int] = defaultdict(int)
    if reasons is not None and reasons.height and judgments is not None:
        exact_pairs = set(
            judgments.filter(pl.col(LABEL) == 2)
            .select([REQUEST_ID, ITEM_ID])
            .iter_rows()
        )
        for source, policy, rid, iid, reason in reasons.filter(
            pl.col("action").is_in(["skipped_pre", "skipped_final"])
        ).select(["source", "policy", REQUEST_ID, ITEM_ID, "reason"]).iter_rows():
            if _is_hard_reason(str(reason)) and (rid, iid) in exact_pairs:
                hard_exact_blocked[(str(source), str(policy), rid)] += 1

    grouped: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in lists.select(
        ["source", "policy", REQUEST_ID, ITEM_ID, "final_rank", "origin", "action", "reason"]
    ).sort(["source", "policy", REQUEST_ID, "final_rank"]).iter_rows(named=True):
        grouped[(row["source"], row["policy"])][row[REQUEST_ID]].append(row)

    for (source, policy), by_request in sorted(grouped.items()):
        returned_rows = []
        all_items = set()
        total_slots = 0
        missing_class_slots = 0
        repeated_queries = 0
        underfilled = 0
        underfilled_slots = 0
        relaxed_slots = 0
        relaxed_queries = 0
        hard_violations = 0
        blocked_exact = 0
        ild_values = []
        for rid in ids:
            rows = sorted(by_request.get(rid, []), key=lambda r: int(r["final_rank"]))
            items = [str(r[ITEM_ID]) for r in rows]
            if len(set(items)) != len(items):
                raise ValueError(f"{split}/{source}/{policy}: duplicate items for {rid}")
            if any(
                int(r["final_rank"]) != pos
                for pos, r in enumerate(rows, start=1)
            ):
                raise ValueError(f"{split}/{source}/{policy}: non-contiguous rank for {rid}")
            if len(items) > top_k:
                raise ValueError(f"{split}/{source}/{policy}: over top_k for {rid}")
            underfilled_slots += top_k - len(items)
            if len(items) < top_k:
                underfilled += 1
            soft_back = sum(r["action"] == "backfilled" and r["reason"] == f"quota_{policy}" for r in rows)
            relaxed_slots += soft_back
            if soft_back:
                relaxed_queries += 1
            total_slots += len(items)
            returned_rows.extend(items)
            all_items.update(items)
            missing_class_slots += sum(not classes.get(i, "") for i in items)
            names = [titles.get(i, "") for i in items if titles.get(i, "")]
            repeated = len(names) != len(set(names))
            if repeated:
                repeated_queries += 1
            ild = None
            if len(items) > 1:
                matrix = np.stack([normalized[i] for i in items])
                sim = np.clip(matrix @ matrix.T, -1.0, 1.0)
                ild = float((1.0 - sim)[np.triu_indices(len(items), 1)].mean())
                ild_values.append(ild)
            blocked_exact += hard_exact_blocked.get((source, policy, rid), 0)
            per_rows.append(
                {
                    "split": split,
                    "source": source,
                    "policy": policy,
                    REQUEST_ID: rid,
                    "returned_count": len(items),
                    "ild_10": ild,
                    "repeated_title": repeated,
                    "underfilled": len(items) < top_k,
                    "missing_class_slots": sum(not classes.get(i, "") for i in items),
                    "relaxed_slots": soft_back,
                    "hard_violations": 0,
                    "blocked_exact": hard_exact_blocked.get((source, policy, rid), 0),
                }
            )
        summary_rows.append(
            {
                "split": split,
                "source": source,
                "policy": policy,
                "n_requests": len(ids),
                "n_ild": len(ild_values),
                "ild_10": fmean(ild_values) if ild_values else None,
                "repeated_title_queries": repeated_queries,
                "repeated_title_share": repeated_queries / len(ids) if ids else None,
                "underfilled": underfilled,
                "underfilled_slots": underfilled_slots,
                "relaxed_slots": relaxed_slots,
                "relaxed_queries": relaxed_queries,
                "missing_class_slots": missing_class_slots,
                "missing_class_share": (
                    missing_class_slots / total_slots if total_slots else None
                ),
                "total_returned_slots": total_slots,
                "unique_items_returned": len(all_items),
                "catalog_coverage": len(all_items) / catalog_size if catalog_size else None,
                "hard_violations": hard_violations,
                "blocked_exact_pairs": blocked_exact,
            }
        )
    per_request = (
        pl.DataFrame(per_rows, orient="row")
        if per_rows
        else pl.DataFrame(
            schema={
                "split": pl.String,
                "source": pl.String,
                "policy": pl.String,
                REQUEST_ID: pl.String,
                "returned_count": pl.Int64,
                "ild_10": pl.Float64,
                "repeated_title": pl.Boolean,
                "underfilled": pl.Boolean,
                "missing_class_slots": pl.Int64,
                "relaxed_slots": pl.Int64,
                "hard_violations": pl.Int64,
                "blocked_exact": pl.Int64,
            }
        )
    )
    return summary_rows, per_request


def build_policy_bootstrap(
    per_request: pl.DataFrame, *, split: str
) -> list[dict]:
    comparisons = []
    if per_request.height == 0:
        return comparisons
    combos = sorted(
        {(row["source"], row["policy"]) for row in per_request.select(["source", "policy"]).unique().to_dicts()}
    )
    for source, policy in combos:
        if policy == "control":
            continue
        for metric in RELEVANCE_METRICS:
            a = per_request.filter(
                (pl.col("source") == source)
                & (pl.col("policy") == policy)
                & (pl.col("metric") == metric)
                & (pl.col("k") == 10)
            )
            b = per_request.filter(
                (pl.col("source") == source)
                & (pl.col("policy") == "control")
                & (pl.col("metric") == metric)
                & (pl.col("k") == 10)
            )
            stats = paired_bootstrap(a, b, n_boot=10000, seed=42)
            comparisons.append(
                {
                    "split": split,
                    "source": source,
                    "policy": policy,
                    "reference": "control",
                    "metric": metric,
                    "k": 10,
                    **stats,
                }
            )
    return comparisons


def combine_summaries(
    relevance_records: list[dict], diversity_rows: list[dict]
) -> dict:
    """Сводка по (split, source, policy): relevance@10 + diversity."""
    by_key: dict[tuple[str, str, str], dict] = {}
    for row in diversity_rows:
        key = (row["split"], row["source"], row["policy"])
        by_key.setdefault(key, {**row})
    for rec in relevance_records:
        key = (rec["split"], rec["source"], rec["policy"])
        entry = by_key.setdefault(
            key, {"split": key[0], "source": key[1], "policy": key[2]}
        )
        entry[f"{rec['metric']}_{rec['k']}"] = rec["value"]
        entry[f"n_{rec['metric']}"] = rec["n_scored"]
        entry[f"n_total_{rec['metric']}"] = rec["n_total"]
        entry[f"exclusions_{rec['metric']}"] = rec["exclusions"]
    return {
        f"{split}|{source}|{policy}": value
        for (split, source, policy), value in sorted(by_key.items())
    }
