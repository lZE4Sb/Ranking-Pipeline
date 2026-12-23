"""Оценка rerank-эксперимента 09а/09b: full_catalog, judged_pool, bootstrap."""

from __future__ import annotations

import json
from collections import defaultdict
from statistics import fmean

import numpy as np
import polars as pl

from src.benchmark.evaluation import percentile_bootstrap_paired
from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.metrics import evaluate_protocol

FULL_PROTOCOL = "full_catalog"
JUDGED_PROTOCOL = "judged_pool"


def predictions_from_order(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.select(
        [REQUEST_ID, ITEM_ID, (-pl.col("final_rank").cast(pl.Float64)).alias("score")]
    )


def _records_and_per_request(
    ids: list[str],
    judgments: pl.DataFrame,
    method_frames: dict[str, pl.DataFrame],
    specs: dict[str, dict],
    cfg_metrics,
    *,
    split: str,
    protocol: str,
    metric_names: list[str],
    ks: list[int],
) -> tuple[list[dict], pl.DataFrame]:
    records = []
    per_frames = []
    min_label = int(cfg_metrics.min_label)
    for k in ks:
        for method, frame in method_frames.items():
            spec = specs[method]
            result = evaluate_protocol(
                protocol,
                ids,
                predictions_from_order(frame),
                judgments,
                k=k,
                min_label=min_label,
                metrics=metric_names,
            )
            for metric_res in result.values():
                records.append(
                    {
                        "split": split,
                        "protocol": protocol,
                        "method": method,
                        "source": spec["source"],
                        "depth": spec["depth"],
                        "variant": spec["variant"],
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
                        pl.lit(protocol).alias("protocol"),
                        pl.lit(method).alias("method"),
                        pl.lit(spec["source"]).alias("source"),
                        pl.lit(spec["depth"]).cast(pl.Int64).alias("depth"),
                        pl.lit(spec["variant"]).alias("variant"),
                        pl.lit(metric_res.metric).alias("metric"),
                        pl.lit(metric_res.k).cast(pl.Int64).alias("k"),
                        pl.lit(metric_res.min_label).cast(pl.Int64).alias("min_label"),
                    )
                )
    if not per_frames:
        return records, pl.DataFrame()
    return records, pl.concat(per_frames, how="vertical")


def records_table(records: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "split": r["split"],
                "protocol": r["protocol"],
                "method": r["method"],
                "source": r["source"],
                "depth": r["depth"],
                "variant": r["variant"],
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


def _per_request_metric(
    per_request: pl.DataFrame, method: str, metric: str, k: int
) -> dict[str, tuple[float | None, str]]:
    subset = per_request.filter(
        (pl.col("method") == method)
        & (pl.col("metric") == metric)
        & (pl.col("k") == k)
    )
    if subset[REQUEST_ID].n_unique() != subset.height:
        raise ValueError(f"duplicate per-request rows for {method}, {metric}@{k}")
    return {
        rid: (value, status)
        for rid, value, status in subset.select(
            [REQUEST_ID, "value", "status"]
        ).iter_rows()
    }


def _assert_same_per_request(
    per_request: pl.DataFrame,
    method_a: str,
    method_b: str,
    metric: str,
    k: int,
    *,
    context: str,
) -> None:
    a = _per_request_metric(per_request, method_a, metric, k)
    b = _per_request_metric(per_request, method_b, metric, k)
    if set(a) != set(b):
        raise ValueError(f"{context}: request sets differ for {metric}@{k}")
    for rid in sorted(a):
        va, sa = a[rid]
        vb, sb = b[rid]
        if sa != sb:
            raise ValueError(f"{context}: status mismatch for {rid} {metric}@{k}")
        if va is None or vb is None:
            if va is not None or vb is not None:
                raise ValueError(f"{context}: null mismatch for {rid} {metric}@{k}")
        elif abs(float(va) - float(vb)) > 1e-15:
            raise ValueError(
                f"{context}: value mismatch for {rid} {metric}@{k}: {va} != {vb}"
            )


def validate_full_catalog_invariants(
    per_request: pl.DataFrame,
    ids: list[str],
    frames: dict[str, pl.DataFrame],
    specs: dict[str, dict],
    *,
    split: str,
    ks: list[int],
) -> None:
    sources = sorted({spec["source"] for spec in specs.values()})
    for source in sources:
        control = source
        frame_control = frames[control]
        control_present = set(frame_control[REQUEST_ID].to_list())
        control_empty = [rid for rid in ids if rid not in control_present]
        for variant, spec in specs.items():
            if spec["source"] != source or spec["depth"] is None:
                continue
            depth = int(spec["depth"])
            frame_variant = frames[variant]
            variant_present = set(frame_variant[REQUEST_ID].to_list())
            variant_empty = [rid for rid in ids if rid not in variant_present]
            if variant_empty != control_empty:
                raise ValueError(
                    f"{split}/{source} N={depth}: empty outputs changed vs control"
                )
            if depth == 10 and 10 in ks:
                for metric in ("recall", "judged"):
                    _assert_same_per_request(
                        per_request,
                        variant,
                        control,
                        metric,
                        10,
                        context=f"{split}/{source} N={depth}",
                    )
            if 100 in ks:
                for metric in ("recall", "judged"):
                    _assert_same_per_request(
                        per_request,
                        variant,
                        control,
                        metric,
                        100,
                        context=f"{split}/{source} N={depth}",
                    )


def evaluate_full_catalog(
    ids: list[str],
    judgments: pl.DataFrame,
    frames: dict[str, pl.DataFrame],
    specs: dict[str, dict],
    cfg_metrics,
    *,
    split: str,
) -> tuple[list[dict], pl.DataFrame]:
    ks = sorted({int(k) for k in cfg_metrics.ks})
    metric_names = list(cfg_metrics.protocols[FULL_PROTOCOL])
    if not metric_names:
        raise ValueError("metrics.protocols.full_catalog must not be empty")
    records, per_request = _records_and_per_request(
        ids,
        judgments,
        frames,
        specs,
        cfg_metrics,
        split=split,
        protocol=FULL_PROTOCOL,
        metric_names=metric_names,
        ks=ks,
    )
    validate_full_catalog_invariants(
        per_request, ids, frames, specs, split=split, ks=ks
    )
    return records, per_request


def evaluate_judged_pool(
    ids: list[str],
    judgments: pl.DataFrame,
    baseline: pl.DataFrame,
    variants: dict[int, pl.DataFrame],
    cfg_metrics,
    *,
    split: str,
) -> tuple[list[dict], pl.DataFrame]:
    expected_keys = set(
        judgments.filter(pl.col(REQUEST_ID).is_in(ids))
        .select([REQUEST_ID, ITEM_ID])
        .iter_rows()
    )
    base_keys = set(baseline.select([REQUEST_ID, ITEM_ID]).iter_rows())
    if base_keys != expected_keys:
        raise ValueError(f"{split}: BM25 judged_pool keys differ from judgments")
    frames = {"bm25": baseline}
    specs = {"bm25": {"source": "bm25", "depth": None, "variant": "control"}}
    for depth in sorted(variants):
        frame = variants[depth]
        keys = set(frame.select([REQUEST_ID, ITEM_ID]).iter_rows())
        if keys != expected_keys:
            raise ValueError(
                f"{split}: judged_pool keys differ from judgments for N={depth}"
            )
        method = f"bm25:N={depth}"
        frames[method] = frame
        specs[method] = {
            "source": "bm25",
            "depth": int(depth),
            "variant": f"rerank_N={depth}",
        }
    metric_names = list(cfg_metrics.protocols[JUDGED_PROTOCOL])
    if metric_names != ["ndcg"]:
        raise ValueError("metrics.protocols.judged_pool must be [ndcg]")
    records, per_request = _records_and_per_request(
        ids,
        judgments,
        frames,
        specs,
        cfg_metrics,
        split=split,
        protocol=JUDGED_PROTOCOL,
        metric_names=metric_names,
        ks=[10],
    )
    return records, per_request


def compute_ceilings(
    ids: list[str],
    judgments: pl.DataFrame,
    source_lists: dict[str, pl.DataFrame],
    depths: list[int],
) -> dict:
    exact: dict[str, set[str]] = defaultdict(set)
    for rid, iid in judgments.filter(pl.col(LABEL) == 2).select(
        [REQUEST_ID, ITEM_ID]
    ).iter_rows():
        exact[rid].add(iid)
    eval_ids = sorted(exact)
    result = {}
    for source, frame in source_lists.items():
        by_request: dict[str, list[str]] = defaultdict(list)
        for rid, iid in frame.sort([REQUEST_ID, "source_rank"]).select(
            [REQUEST_ID, ITEM_ID]
        ).iter_rows():
            by_request[rid].append(iid)
        per_depth = {}
        for depth in sorted(set(int(d) for d in depths)):
            vals = []
            counts = []
            for rid in eval_ids:
                found = sum(1 for iid in by_request.get(rid, [])[:depth] if iid in exact[rid])
                vals.append(min(10, found) / len(exact[rid]))
                counts.append(found)
            per_depth[str(depth)] = {
                "ceiling_recall_10": fmean(vals) if vals else None,
                "n_scored_exact": len(vals),
                "exact_found_avg": fmean(counts) if counts else None,
            }
        result[source] = per_depth
    return result


def output_diagnostics(ids: list[str], frames: dict[str, pl.DataFrame]) -> dict:
    n = len(ids)
    out = {}
    for method, frame in frames.items():
        present = set(frame[REQUEST_ID].to_list())
        empty = sum(1 for rid in ids if rid not in present)
        out[method] = {
            "n_requests": n,
            "requests_with_output": n - empty,
            "empty_outputs": empty,
            "empty_output_share": empty / n if n else None,
            "candidates": int(frame.height),
        }
    return out


def paired_bootstrap(
    first: pl.DataFrame, second: pl.DataFrame, *, n_boot: int = 10000, seed: int = 42
) -> dict:
    stats = percentile_bootstrap_paired(first, second, n_boot=n_boot, seed=seed)
    a = first.filter(
        (pl.col("status") == "scored") & pl.col("value").is_not_null()
    ).select([REQUEST_ID, pl.col("value").alias("a")])
    b = second.filter(
        (pl.col("status") == "scored") & pl.col("value").is_not_null()
    ).select([REQUEST_ID, pl.col("value").alias("b")])
    joined = a.join(b, on=REQUEST_ID, how="inner").sort(REQUEST_ID)
    if joined.height:
        diff = (joined["a"].cast(pl.Float64) - joined["b"].cast(pl.Float64)).to_numpy()
        wins = int((diff > 0).sum())
        ties = int((diff == 0).sum())
        losses = int((diff < 0).sum())
    else:
        wins = ties = losses = 0
    return {**stats, "wins": wins, "ties": ties, "losses": losses}


def build_bootstrap(
    per_request: pl.DataFrame,
    specs: dict[str, dict],
    *,
    split: str,
) -> dict:
    metric_keys = sorted(
        {
            (row["metric"], int(row["k"]))
            for row in per_request.select(["metric", "k"]).unique().to_dicts()
        }
    )
    sources = sorted({spec["source"] for spec in specs.values()})
    comparisons = []
    for source in sources:
        control = source
        variants = [
            (method, spec)
            for method, spec in specs.items()
            if spec["source"] == source and spec["depth"] is not None
        ]
        variants.sort(key=lambda item: int(item[1]["depth"]))
        for method, spec in variants:
            for metric, k in metric_keys:
                a = per_request.filter(
                    (pl.col("method") == method)
                    & (pl.col("metric") == metric)
                    & (pl.col("k") == k)
                )
                b = per_request.filter(
                    (pl.col("method") == control)
                    & (pl.col("metric") == metric)
                    & (pl.col("k") == k)
                )
                stats = paired_bootstrap(a, b, n_boot=10000, seed=42)
                comparisons.append(
                    {
                        "split": split,
                        "source": source,
                        "depth": int(spec["depth"]),
                        "method": method,
                        "reference": control,
                        "metric": metric,
                        "k": int(k),
                        **stats,
                    }
                )
    cross = []
    for method, reference in (
        ("rrf:N=50", "dense:N=50"),
        ("rrf:N=50", "dense:N=20"),
    ):
        if method not in specs or reference not in specs:
            continue
        for metric, k in metric_keys:
            a = per_request.filter(
                (pl.col("method") == method)
                & (pl.col("metric") == metric)
                & (pl.col("k") == k)
            )
            b = per_request.filter(
                (pl.col("method") == reference)
                & (pl.col("metric") == metric)
                & (pl.col("k") == k)
            )
            stats = paired_bootstrap(a, b, n_boot=10000, seed=42)
            cross.append(
                {
                    "split": split,
                    "kind": "cross_source",
                    "method": method,
                    "reference": reference,
                    "metric": metric,
                    "k": int(k),
                    **stats,
                }
            )
    return {"comparisons": comparisons, "cross_comparisons": cross}


def build_judged_pool_bootstrap(
    per_request: pl.DataFrame, *, split: str
) -> list[dict]:
    comparisons = []
    methods = sorted(
        set(per_request["method"].unique().to_list()) - {"bm25"}
    )
    for method in methods:
        a = per_request.filter(
            (pl.col("method") == method)
            & (pl.col("metric") == "ndcg")
            & (pl.col("k") == 10)
        )
        b = per_request.filter(
            (pl.col("method") == "bm25")
            & (pl.col("metric") == "ndcg")
            & (pl.col("k") == 10)
        )
        stats = paired_bootstrap(a, b, n_boot=10000, seed=42)
        comparisons.append(
            {
                "split": split,
                "protocol": JUDGED_PROTOCOL,
                "method": method,
                "reference": "bm25",
                "metric": "ndcg",
                "k": 10,
                **stats,
            }
        )
    return comparisons
