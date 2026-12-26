"""Сравнение готовых поисковых и рекомендательных цепочек (benchmark B/C, этап 13a)."""

from __future__ import annotations

import csv
import json
import math
import platform
import re
import shutil
import subprocess
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from src.compare.reader import (
    ArtifactError,
    PERSONAL_NOVEL_SOURCES,
    PERSONAL_SOURCES,
    PERSONAL_TRAIN_DATES,
    InputCache,
    _require,
    load_personal_run,
    load_wands_hybrid,
    load_wands_rerank,
    personal_protocol,
    sha256_file,
    verify_wands_saved_metrics,
    wands_chain_metrics,
)

SUMMARY_COLUMNS = [
    "benchmark", "task", "date", "protocol", "chain", "status",
    "run_id", "source", "reader", "parent_run_id", "change_reason",
    "changed_table_sha256", "code_version", "debug", "test_used",
    "n_requests", "n_scored", "n_excluded", "exclusions_json",
    "recall_10", "recall_100", "mrr_10", "judged_10",
    "coverage", "n_underfilled", "n_empty_outputs", "catalog_size",
    "groups_nonconstant", "positive_pairs", "target_share",
    "artifact_bytes", "peak_memory_bytes", "peak_memory_unit",
    "cost_status", "measured_cost_json", "note",
]
PER_REQUEST_COLUMNS = [
    "benchmark", "task", "date", "protocol", "chain", "request_id",
    "recall_10", "recall_100", "mrr_10", "judged_10",
    "status_recall_10", "status_recall_100", "status_mrr_10", "status_judged_10",
]


def _is_number(value) -> bool:
    return type(value) in (int, float)


def validate_compare_config(root) -> dict:
    """Проверить конфиг compare и вернуть нормализованные chains/pairs."""
    _require("compare" in root, "missing compare section")
    for other in ("retailrocket", "personal", "data", "retrieval", "metrics",
                  "model", "search", "feature_experiment", "benchmark", "hybrid",
                  "rerank", "policies"):
        _require(other not in root, f"compare profile cannot contain '{other}'")
    general = root.get("general")
    _require(isinstance(general, dict), "general section required")
    _require(type(general.get("seed")) is int and 0 <= general["seed"] < 2**32,
             "general.seed invalid")
    _require(type(general.get("debug")) is bool, "general.debug must be bool")
    cfg = root["compare"]
    _require(hasattr(cfg, "keys"), "compare must be a mapping")
    output_root = cfg.get("output_root")
    _require(isinstance(output_root, str) and output_root.strip(), "compare.output_root invalid")
    run_id = cfg.get("run_id")
    _require(isinstance(run_id, str) and bool(run_id)
             and run_id not in (".", "..")
             and re.fullmatch(r"[A-Za-z0-9._-]+", run_id),
             "compare.run_id invalid")
    n_boot = cfg.get("bootstrap_n", 10000)
    _require(type(n_boot) is int and n_boot > 0, "compare.bootstrap_n must be positive int")
    seed = cfg.get("bootstrap_seed", 42)
    _require(type(seed) is int, "compare.bootstrap_seed must be int")
    chains_raw = cfg.get("chains")
    _require(isinstance(chains_raw, list) and bool(chains_raw), "compare.chains must be non-empty")
    chains = {}
    for raw in chains_raw:
        _require(hasattr(raw, "get"), "chain must be a mapping")
        name = raw.get("name")
        _require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9._-]+", name),
                 "chain name invalid")
        _require(name not in chains, f"duplicate chain {name!r}")
        task = raw.get("task")
        _require(task in ("personal", "search"), f"{name}: task must be personal or search")
        benchmark = raw.get("benchmark", "B")
        _require(isinstance(benchmark, str) and benchmark, f"{name}: benchmark invalid")
        reader = raw.get("reader")
        _require(reader in ("personal", "wands_hybrid", "wands_rerank"),
                 f"{name}: unsupported reader {reader!r}")
        run_dir = raw.get("run_dir")
        _require(isinstance(run_dir, str) and run_dir.strip(), f"{name}: run_dir invalid")
        budget = raw.get("budget", 100)
        _require(type(budget) is int and budget > 0, f"{name}: budget invalid")
        dates = raw.get("dates")
        _require(isinstance(dates, list) and bool(dates)
                 and all(isinstance(d, str) and d for d in dates)
                 and len(set(dates)) == len(dates), f"{name}: dates invalid")
        protocol = raw.get("protocol")
        chain = {
            "name": name, "task": task, "benchmark": benchmark, "reader": reader,
            "run_dir": str(Path(run_dir)), "budget": budget,
            "dates": list(dates), "protocol": protocol,
        }
        if reader == "personal":
            _require(task == "personal", f"{name}: personal reader requires task personal")
            source = raw.get("source")
            _require(source in PERSONAL_SOURCES, f"{name}: unsupported personal source {source!r}")
            _require(protocol == personal_protocol(source), f"{name}: protocol/source mismatch")
            _require(all(d in PERSONAL_TRAIN_DATES for d in dates),
                     f"{name}: only train dates allowed")
            _require(budget == 100, f"{name}: personal budget must be 100")
            chain.update(source=source, protocol=protocol)
        elif reader == "wands_hybrid":
            _require(task == "search", f"{name}: wands task must be search")
            method = raw.get("method")
            _require(method in ("bm25", "dense"), f"{name}: WANDS method must be bm25 or dense")
            _require(dates == ["train"], f"{name}: WANDS dates must be ['train']")
            _require(protocol == "full_catalog", f"{name}: WANDS protocol must be full_catalog")
            _require(budget == 100, f"{name}: WANDS budget must be 100")
            chain.update(source=method, method=method, protocol="full_catalog")
        else:
            _require(task == "search", f"{name}: wands task must be search")
            source = raw.get("source")
            _require(source in ("bm25", "dense", "rrf"), f"{name}: rerank source invalid")
            depth = raw.get("depth")
            _require(type(depth) is int and depth > 0, f"{name}: rerank depth invalid")
            hybrid_run_dir = raw.get("hybrid_run_dir")
            _require(isinstance(hybrid_run_dir, str) and hybrid_run_dir.strip(),
                     f"{name}: hybrid_run_dir invalid")
            _require(dates == ["train"], f"{name}: WANDS dates must be ['train']")
            _require(protocol == "full_catalog", f"{name}: WANDS protocol must be full_catalog")
            _require(budget == 100, f"{name}: WANDS budget must be 100")
            chain.update(
                source=source, depth=depth, method=f"{source}:N={depth}",
                hybrid_run_dir=str(Path(hybrid_run_dir)), protocol="full_catalog",
            )
            for opt in ("model", "revision"):
                if raw.get(opt) is not None:
                    _require(isinstance(raw.get(opt), str) and raw.get(opt),
                             f"{name}: {opt} invalid")
                    chain[opt] = raw[opt]
        variant_keys = ("parent_run_id", "changed_table", "table_sha256", "change_reason")
        present = [k for k in variant_keys if raw.get(k) is not None]
        if present:
            _require(len(present) == len(variant_keys),
                     f"{name}: variant contract requires parent_run_id, changed_table, table_sha256, change_reason")
            _require(isinstance(raw.get("parent_run_id"), str) and raw["parent_run_id"].strip(),
                     f"{name}: parent_run_id invalid")
            _require(isinstance(raw.get("change_reason"), str) and raw["change_reason"].strip(),
                     f"{name}: change_reason invalid")
            table = raw.get("changed_table")
            _require(isinstance(table, str) and table.strip() and ".." not in Path(table).parts,
                     f"{name}: changed_table invalid")
            sha = raw.get("table_sha256")
            _require(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha),
                     f"{name}: table_sha256 invalid")
            chain["variant"] = {
                "parent_run_id": raw["parent_run_id"],
                "changed_table": table,
                "table_sha256": sha,
                "change_reason": raw["change_reason"],
            }
        chains[name] = chain
    pairs_raw = cfg.get("pairs")
    _require(isinstance(pairs_raw, list) and bool(pairs_raw), "compare.pairs must be non-empty")
    pairs = []
    names = set()
    for raw in pairs_raw:
        _require(hasattr(raw, "get"), "pair must be a mapping")
        name = raw.get("name")
        _require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9._-]+", name),
                 "pair name invalid")
        _require(name not in names, f"duplicate pair {name!r}")
        names.add(name)
        left, right = raw.get("left"), raw.get("right")
        _require(left in chains and right in chains, f"{name}: unknown chain")
        _require(left != right, f"{name}: left and right must differ")
        lc, rc = chains[left], chains[right]
        _require(lc["task"] == rc["task"], f"{name}: task mismatch")
        protocol = raw.get("protocol")
        _require(protocol == lc["protocol"] == rc["protocol"],
                 f"{name}: protocol mismatch between chains/pair")
        dates = raw.get("dates")
        _require(isinstance(dates, list) and bool(dates)
                 and all(isinstance(d, str) and d for d in dates)
                 and len(set(dates)) == len(dates), f"{name}: dates invalid")
        _require(all(d in lc["dates"] and d in rc["dates"] for d in dates),
                 f"{name}: pair date missing from chain dates")
        benchmark = raw.get("benchmark", "C")
        _require(isinstance(benchmark, str) and benchmark, f"{name}: benchmark invalid")
        fixed = raw.get("fixed_candidates", False)
        _require(type(fixed) is bool, f"{name}: fixed_candidates must be bool")
        pairs.append({
            "name": name, "benchmark": benchmark, "left": left, "right": right,
            "dates": list(dates), "protocol": protocol,
            "fixed_candidates": fixed,
            "task": lc["task"],
        })
    return {
        "output_root": output_root, "run_id": run_id,
        "bootstrap_n": n_boot, "bootstrap_seed": seed,
        "chains": chains, "pairs": pairs,
        "debug": bool(general["debug"]),
    }


def _git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "polars", "catboost", "scipy", "implicit", "threadpoolctl"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _personal_wide(per: pl.DataFrame, source: str) -> pl.DataFrame:
    wide = None
    for metric, k, name in (("recall", 10, "recall_10"),
                            ("recall", 100, "recall_100"),
                            ("mrr", 10, "mrr_10")):
        sub = per.filter(
            (pl.col("source") == source) & (pl.col("metric") == metric)
            & (pl.col("k") == k)
        ).select(
            "request_id",
            pl.col("value").cast(pl.Float64).alias(name),
            pl.col("status").alias(f"status_{name}"),
        ).sort("request_id")
        wide = sub if wide is None else wide.join(sub, on="request_id", how="full", coalesce=True)
    assert wide is not None
    wide = wide.sort("request_id").with_columns(
        pl.lit(None, dtype=pl.Float64).alias("judged_10"),
        pl.lit("not_applicable").alias("status_judged_10"),
    )
    return wide.select(
        "request_id", "recall_10", "recall_100", "mrr_10", "judged_10",
        "status_recall_10", "status_recall_100", "status_mrr_10", "status_judged_10",
    )


def _empty_wide() -> pl.DataFrame:
    return pl.DataFrame(schema={
        "request_id": pl.String,
        "recall_10": pl.Float64, "recall_100": pl.Float64,
        "mrr_10": pl.Float64, "judged_10": pl.Float64,
        "status_recall_10": pl.String, "status_recall_100": pl.String,
        "status_mrr_10": pl.String, "status_judged_10": pl.String,
    })


def _validate_variant(chain: dict, cache: InputCache) -> dict:
    variant = chain.get("variant")
    if not variant:
        return {"parent_run_id": None, "change_reason": None, "changed_table_sha256": None}
    table = Path(chain["run_dir"]) / variant["changed_table"]
    _require(table.is_file(), f"{chain['name']}: changed table missing")
    _require(cache.file_sha(table) == variant["table_sha256"],
             f"{chain['name']}: changed table checksum differs from declared table_sha256")
    return {
        "parent_run_id": variant["parent_run_id"],
        "change_reason": variant["change_reason"],
        "changed_table_sha256": variant["table_sha256"],
    }


def _personal_row(
    run,
    chain: dict,
    date: str,
    cache: InputCache,
) -> tuple[dict, pl.DataFrame | None, dict, dict]:
    tag = run.tag_for(date, "train")
    summary = run.summaries[tag]
    source = chain["source"]
    variant = _validate_variant(chain, cache)
    meta = run.metadata
    base = {
        "benchmark": chain["benchmark"], "task": chain["task"], "date": date,
        "protocol": chain["protocol"], "chain": chain["name"],
        "run_id": meta.get("run_id"), "source": source, "reader": "personal",
        **variant,
        "code_version": meta.get("code_version"), "debug": meta.get("debug"),
        "test_used": False,
        "artifact_bytes": None, "peak_memory_bytes": meta.get("peak_memory_bytes"),
        "peak_memory_unit": "bytes",
        "cost_status": "not_separately_measured",
        "measured_cost_json": json.dumps({
            "note": "ALS/retrieve/rank/evaluate timings are shared across sources; see manifest.stage_costs",
        }, ensure_ascii=False, sort_keys=True),
    }
    if source not in summary.get("sources", {}):
        row = {c: base.get(c) for c in SUMMARY_COLUMNS}
        row.update({
            "status": "missing",
            "note": f"source {source} is not present in saved evaluation for {date}",
        })
        return row, None, {}, {}
    m = summary["sources"][source]
    exclusions = {
        "recall_10": m.get("exclusions_recall10", {}),
        "mrr_10": m.get("exclusions_mrr", {}),
    }
    row = {
        **base,
        "status": "ok",
        "n_requests": m.get("n_requests"),
        "n_scored": m.get("n_scored"),
        "n_excluded": int(m.get("n_requests", 0)) - int(m.get("n_scored", 0)),
        "exclusions_json": json.dumps(exclusions, ensure_ascii=False, sort_keys=True),
        "recall_10": m.get("recall_10"),
        "recall_100": m.get("recall_100"),
        "mrr_10": m.get("mrr_10"),
        "judged_10": None,
        "coverage": m.get("catalog_coverage"),
        "n_underfilled": m.get("n_underfilled"),
        "n_empty_outputs": m.get("n_empty_outputs"),
        "catalog_size": summary.get("catalog"),
        "groups_nonconstant": m.get("groups_nonconstant"),
        "positive_pairs": m.get("positive_pairs"),
        "target_share": m.get("target_share"),
        "note": "",
    }
    folder = run.run_dir / tag
    file_name = "ranked_candidates.parquet" if source == "hybrid_ranked" else "candidates.parquet"
    row["artifact_bytes"] = (folder / file_name).stat().st_size
    wide = _personal_wide(run.per_requests[tag], source)
    breakdown = {
        "overall": {k: m.get(k) for k in (
            "n_requests", "n_scored", "n_targets", "n_unreachable",
            "n_hit10", "n_hit100", "recall_10", "recall_100", "mrr_10",
            "catalog_coverage", "n_underfilled", "backfill_share",
            "groups_nonconstant", "positive_pairs",
        )},
        "subgroups": summary.get("subgroups", {}).get(source, {}),
    }
    stored = {
        "run": run, "reader": "personal", "source": source,
        "protocol": chain["protocol"], "date": date,
        "chain": chain, "summary": summary,
    }
    return row, wide, breakdown, stored


def _wands_row(
    chain: dict,
    cache: InputCache,
    *,
    debug: bool,
) -> tuple[dict, pl.DataFrame, dict, dict]:
    variant = _validate_variant(chain, cache)
    if chain["reader"] == "wands_hybrid":
        run = load_wands_hybrid(
            chain["run_dir"], cache=cache, expected_debug=debug,
            expected_budget=chain["budget"],
        )
        method = chain["method"]
        predictions = run.predictions(method)
        row, wide, metrics = wands_chain_metrics(
            run.request_ids(), predictions, run.judgments, len(run.catalog_ids),
            benchmark=chain["benchmark"], task="search", date="train",
            protocol="full_catalog", chain=chain["name"], budget=chain["budget"],
        )
        verify_wands_saved_metrics(row, metrics, run.summary.get("records", []), method=method)
        timings = run.metadata.get("timings", {})
        if method == "bm25":
            measured = {
                "bm25_build_index_sec": timings.get("bm25_build_index_sec"),
                "bm25_retrieve_sec_scope": "train+validation batch total, not train-only and not p95 latency",
                "bm25_retrieve_sec": timings.get("bm25_retrieve_sec"),
                "p95_latency_sec": None,
            }
        else:
            measured = {
                "dense_generation_total_sec_scope": "items and train+validation queries; cached encoding",
                "dense_generation_total_sec": timings.get("generation", {}).get("generation_total_sec"),
                "dense_build_index_sec": timings.get("dense_build_index_sec"),
                "dense_retrieve_sec_scope": "train+validation batch total, not train-only",
                "dense_retrieve_sec": timings.get("dense_retrieve_sec"),
                "dense_search_latency_train": timings.get("dense_search_latency_train"),
                "dense_search_latency_note": timings.get("dense_search_latency_note"),
            }
        meta = run.metadata
        row.update({
            "run_id": meta.get("run_id"), "source": method, "reader": "wands_hybrid",
            **variant, "code_version": meta.get("code_version"),
            "debug": meta.get("debug"), "test_used": False,
            "artifact_bytes": run.artifact_bytes.get(f"{method}_train.parquet"),
            "peak_memory_bytes": meta.get("peak_memory_bytes"),
            "peak_memory_unit": "bytes",
            "cost_status": "partial_measured",
            "measured_cost_json": json.dumps(measured, ensure_ascii=False, sort_keys=True),
            "note": "",
        })
        breakdown = {"overall": {
            k: row.get(k) for k in (
                "n_requests", "n_scored", "recall_10", "recall_100",
                "mrr_10", "judged_10", "coverage", "n_underfilled",
                "n_empty_outputs", "catalog_size",
            )
        }, "exclusions": json.loads(row["exclusions_json"])}
        stored = {
            "run": run, "reader": "wands_hybrid", "method": method,
            "protocol": "full_catalog", "date": "train", "chain": chain,
            "predictions": predictions, "judgments": run.judgments,
            "requests": run.request_ids(),
        }
        return row, wide, breakdown, stored
    # wands_rerank
    hybrid = load_wands_hybrid(
        chain["hybrid_run_dir"], cache=cache, expected_debug=debug,
        expected_budget=chain["budget"],
    )
    run = load_wands_rerank(
        chain["run_dir"], chain["hybrid_run_dir"], cache=cache,
        expected_debug=debug, expected_budget=chain["budget"],
        expected_model=chain.get("model"), expected_revision=chain.get("revision"),
    )
    source, depth = chain["source"], chain["depth"]
    predictions = run.predictions(source, depth)
    row, wide, metrics = wands_chain_metrics(
        hybrid.request_ids(), predictions, hybrid.judgments, len(hybrid.catalog_ids),
        benchmark=chain["benchmark"], task="search", date="train",
        protocol="full_catalog", chain=chain["name"], budget=chain["budget"],
    )
    verify_wands_saved_metrics(
        row, metrics, run.summary.get("records", []),
        method=f"{source}:N={depth}", depth=depth,
    )
    meta = run.metadata
    timings = meta.get("timings", {})
    measured = {
        "scope": "rerank stage score/rerank timings cover all sources and depths together",
        "shared_score_sec": timings.get("score_sec"),
        "shared_rerank_sec": timings.get("rerank_sec"),
        "per_chain_scoring_sec": None,
    }
    row.update({
        "run_id": meta.get("run_id"), "source": f"{source}:N={depth}",
        "reader": "wands_rerank", **variant,
        "code_version": meta.get("code_version"), "debug": meta.get("debug"),
        "test_used": False,
        "artifact_bytes": run.artifact_bytes.get("reranked_full_catalog_train.parquet"),
        "peak_memory_bytes": meta.get("peak_memory_bytes"),
        "peak_memory_unit": "bytes",
        "cost_status": "not_separately_measured",
        "measured_cost_json": json.dumps(measured, ensure_ascii=False, sort_keys=True),
        "note": "CE20 reranks top-20 inside the dense candidate list; candidate set preserved",
    })
    breakdown = {"overall": {
        k: row.get(k) for k in (
            "n_requests", "n_scored", "recall_10", "recall_100",
            "mrr_10", "judged_10", "coverage", "n_underfilled",
            "n_empty_outputs", "catalog_size",
        )
    }, "exclusions": json.loads(row["exclusions_json"])}
    stored = {
        "run": run, "hybrid": hybrid, "reader": "wands_rerank",
        "method": f"{source}:N={depth}", "source": source, "depth": depth,
        "protocol": "full_catalog", "date": "train", "chain": chain,
        "predictions": predictions, "judgments": hybrid.judgments,
        "requests": hybrid.request_ids(),
    }
    return row, wide, breakdown, stored


def _paired_stat(
    left_values: np.ndarray,
    right_values: np.ndarray,
    *,
    procedure: str,
    n_boot: int,
    seed: int,
) -> dict:
    delta = np.asarray(right_values, dtype=np.float64) - np.asarray(left_values, dtype=np.float64)
    n = delta.shape[0]
    if n == 0:
        return {"delta": None, "low": None, "high": None, "wins": 0, "ties": 0,
                "losses": 0, "n_pairs": 0, "procedure": procedure}
    if procedure == "personal_verify12_batches":
        rng = np.random.default_rng(seed)
        means = np.vstack([
            delta[rng.integers(0, n, size=(100, n))].mean(axis=1)
            for _ in range(max(1, n_boot // 100))
        ])
        ci = np.quantile(means, [0.025, 0.975], axis=0)
    else:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(int(n_boot), n))
        boot = delta[indices].mean(axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        ci = np.array([low, high])
    return {
        "delta": float(delta.mean()),
        "low": float(ci[0]),
        "high": float(ci[1]),
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
        "n_pairs": int(n),
        "procedure": procedure,
    }


def _compare_wide_personal(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    _require(set(left["request_id"].to_list()) == set(right["request_id"].to_list()),
             "paired request ID sets differ")
    joined = left.join(right, on="request_id", how="inner", suffix="_r")
    _require(joined.height == left.height == right.height, "paired request join lost rows")
    metrics_out = {}
    deltas = {}
    paired_ids = None
    for name in ("recall_10", "recall_100", "mrr_10"):
        st = joined.select([
            pl.col(f"status_{name}").alias("sl"),
            pl.col(f"status_{name}_r").alias("sr"),
            pl.col(name).alias("vl"),
            pl.col(f"{name}_r").alias("vr"),
            "request_id",
        ])
        scored_l = set(st.filter(pl.col("sl") == "scored")["request_id"].to_list())
        scored_r = set(st.filter(pl.col("sr") == "scored")["request_id"].to_list())
        _require(scored_l == scored_r, f"different denominator for {name}")
        _require(bool(scored_l), f"empty denominator for {name}")
        ordered = st.filter(pl.col("sl") == "scored").sort("request_id")
        if paired_ids is None:
            paired_ids = ordered["request_id"].to_list()
        else:
            _require(ordered["request_id"].to_list() == paired_ids,
                     "paired request sets differ across metrics")
        deltas[name] = (ordered["vl"].to_numpy(), ordered["vr"].to_numpy())
    n = len(paired_ids or [])
    delta_matrix = np.column_stack([
        deltas[name][1] - deltas[name][0]
        for name in ("recall_10", "recall_100", "mrr_10")
    ]) if n else np.empty((0, 3))
    rng = np.random.default_rng(seed)
    means = np.vstack([
        delta_matrix[rng.integers(0, n, size=(100, n))].mean(axis=1)
        for _ in range(max(1, n_boot // 100))
    ]) if n else np.empty((0, 3))
    ci = np.quantile(means, [0.025, 0.975], axis=0) if n else np.zeros((2, 3))
    for j, name in enumerate(("recall_10", "recall_100", "mrr_10")):
        d = delta_matrix[:, j]
        metrics_out[name] = {
            "delta": float(d.mean()) if n else None,
            "low": float(ci[0, j]) if n else None,
            "high": float(ci[1, j]) if n else None,
            "wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
            "losses": int((d < 0).sum()), "n_pairs": int(n),
            "procedure": "personal_verify12_batches",
        }
    return metrics_out


def _compare_wide_wands(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    _require(set(left["request_id"].to_list()) == set(right["request_id"].to_list()),
             "paired request ID sets differ")
    joined = left.join(right, on="request_id", how="inner", suffix="_r")
    _require(joined.height == left.height == right.height, "paired request join lost rows")
    out = {}
    for name in ("recall_10", "recall_100", "mrr_10", "judged_10"):
        st = joined.select([
            pl.col(f"status_{name}").alias("sl"),
            pl.col(f"status_{name}_r").alias("sr"),
            pl.col(name).alias("vl"),
            pl.col(f"{name}_r").alias("vr"),
            "request_id",
        ])
        scored_l = set(st.filter(pl.col("sl") == "scored")["request_id"].to_list())
        scored_r = set(st.filter(pl.col("sr") == "scored")["request_id"].to_list())
        if name == "judged_10":
            common = sorted(scored_l & scored_r)
            _require(bool(common), "empty judged denominator")
            sel = st.filter(pl.col("request_id").is_in(common)).sort("request_id")
            paired_note = {
                "paired_request_set": "intersection_of_scored_requests",
                "n_left_scored": len(scored_l), "n_right_scored": len(scored_r),
            }
        else:
            _require(scored_l == scored_r, f"different denominator for {name}")
            _require(bool(scored_l), f"empty denominator for {name}")
            sel = st.filter(pl.col("sl") == "scored").sort("request_id")
            paired_note = {
                "paired_request_set": "same_scored_requests",
                "n_left_scored": len(scored_l), "n_right_scored": len(scored_r),
            }
        stat = _paired_stat(
            sel["vl"].to_numpy(), sel["vr"].to_numpy(),
            procedure="wands_percentile_bootstrap_paired",
            n_boot=n_boot, seed=seed,
        )
        # Формат совместим с существующим percentile_bootstrap_paired.
        stat.update({
            "mean_diff": stat["delta"],
            "ci_low": stat["low"], "ci_high": stat["high"],
            "n_common": stat["n_pairs"],
            **paired_note,
        })
        out[name] = stat
    return out


def _check_fixed_candidates(
    left_stored: dict,
    right_stored: dict,
    cache: InputCache,
) -> None:
    if left_stored["reader"] == "personal":
        lc = left_stored["run"].candidates(left_stored["date"], left_stored["source"])
        rc = right_stored["run"].candidates(right_stored["date"], right_stored["source"])
        l = lc.select(["request_id", "item_id"]).sort(["request_id", "item_id"])
        r = rc.select(["request_id", "item_id"]).sort(["request_id", "item_id"])
        _require(l.height == r.height and l.equals(r),
                 "fixed candidate list changed even if Recall@100 matches")
    else:
        l = left_stored["predictions"].select(["request_id", "item_id"]).sort(
            ["request_id", "item_id"]
        )
        r = right_stored["predictions"].select(["request_id", "item_id"]).sort(
            ["request_id", "item_id"]
        )
        _require(l.height == r.height and l.equals(r),
                 "fixed candidate list changed even if Recall@100 matches")


def _pair_explanation(
    left_stored: dict,
    right_stored: dict,
    cache: InputCache,
) -> dict:
    if left_stored["reader"] == "personal":
        left_cand = left_stored["run"].candidates(left_stored["date"], left_stored["source"])
        right_cand = right_stored["run"].candidates(right_stored["date"], right_stored["source"])
        goals = left_stored["run"].judgments(left_stored["date"])
        if left_stored["protocol"] == "novel":
            goals = goals.filter(pl.col("is_novel"))
        goals = goals.filter(pl.col("label") > 0).select(["request_id", "item_id"])
        lc = left_cand.select(
            ["request_id", "item_id", pl.col("final_rank").alias("rank")]
        )
        rc = right_cand.select(
            ["request_id", "item_id", pl.col("final_rank").alias("rank")]
        )
    else:
        lc = left_stored["predictions"].select(["request_id", "item_id", "rank"])
        rc = right_stored["predictions"].select(["request_id", "item_id", "rank"])
        goals = left_stored["judgments"].filter(pl.col("label") >= 2).select(
            ["request_id", "item_id"]
        )
    hits_l = lc.join(goals, on=["request_id", "item_id"], how="semi")
    hits_r = rc.join(goals, on=["request_id", "item_id"], how="semi")
    keys = ["request_id", "item_id"]
    appeared = hits_r.select(keys).join(hits_l.select(keys), on=keys, how="anti").height
    lost = hits_l.select(keys).join(hits_r.select(keys), on=keys, how="anti").height
    min_l = hits_l.group_by("request_id").agg(pl.col("rank").min().alias("left_rank"))
    min_r = hits_r.group_by("request_id").agg(pl.col("rank").min().alias("right_rank"))
    first = min_l.join(min_r, on="request_id", how="full", coalesce=True)
    improved = first.filter(
        pl.col("right_rank").is_not_null() & pl.col("left_rank").is_not_null()
        & (pl.col("right_rank") < pl.col("left_rank"))
    ).height
    worsened = first.filter(
        pl.col("right_rank").is_not_null() & pl.col("left_rank").is_not_null()
        & (pl.col("right_rank") > pl.col("left_rank"))
    ).height
    newly_hit = first.filter(
        pl.col("left_rank").is_null() & pl.col("right_rank").is_not_null()
    ).height
    lost_hit = first.filter(
        pl.col("left_rank").is_not_null() & pl.col("right_rank").is_null()
    ).height
    unchanged = first.filter(
        pl.col("left_rank").is_not_null() & pl.col("right_rank").is_not_null()
        & (pl.col("left_rank") == pl.col("right_rank"))
    ).height
    return {
        "positive_pairs_left": int(hits_l.height),
        "positive_pairs_right": int(hits_r.height),
        "appeared_positive_pairs": int(appeared),
        "lost_positive_pairs": int(lost),
        "requests_with_hit_left": int(hits_l["request_id"].n_unique()),
        "requests_with_hit_right": int(hits_r["request_id"].n_unique()),
        "first_hit_improved": int(improved),
        "first_hit_worsened": int(worsened),
        "first_hit_new": int(newly_hit),
        "first_hit_lost": int(lost_hit),
        "first_hit_unchanged": int(unchanged),
    }


def _reproduce_personal_saved(comparisons: dict, left_stored: dict, right_stored: dict) -> dict | None:
    summary = left_stored.get("summary")
    if summary is None:
        return None
    pair = (left_stored["source"], right_stored["source"])
    mapping = {
        ("recent_then_pop", "hybrid"): "hybrid_vs_recent_then_pop",
        ("hybrid", "hybrid_ranked"): "hybrid_ranked_vs_hybrid",
        ("novel_only_pop", "novel_als"): "novel_als_vs_novel_only_pop",
    }
    key = mapping.get(pair)
    if key is None:
        return None
    saved = summary.get("comparisons", {}).get(key)
    if saved is None:
        return None
    for metric in ("recall_10", "recall_100", "mrr_10"):
        for field in ("delta", "low", "high"):
            _require(abs(float(comparisons[metric][field]) - float(saved[metric][field])) <= 1e-12,
                     f"saved personal interval differs: {key}/{metric}/{field}")
        for field in ("wins", "ties", "losses"):
            _require(int(comparisons[metric][field]) == int(saved[metric][field]),
                     f"saved personal counts differ: {key}/{metric}/{field}")
    return key


def _reproduce_wands_saved(
    comparisons: dict,
    left_stored: dict,
    right_stored: dict,
) -> str | None:
    if right_stored["reader"] == "wands_rerank" and left_stored["reader"] == "wands_hybrid":
        if not (left_stored["method"] == "dense" and right_stored["source"] == "dense"):
            return None
        method = right_stored["method"]
        reference = "dense"
        boot = right_stored["run"].bootstrap.get("comparisons", [])
        checked = 0
        for metric, k in (("recall", 10), ("recall", 100), ("mrr", 10), ("judged", 10)):
            key = ("recall_10" if metric == "recall" and k == 10 else
                   "recall_100" if metric == "recall" else
                   "mrr_10" if metric == "mrr" else "judged_10")
            recs = [
                r for r in boot
                if r.get("method") == method and r.get("reference") == reference
                and r.get("source") == "dense" and r.get("metric") == metric
                and int(r.get("k", -1)) == k
            ]
            if not recs:
                continue
            _require(len(recs) == 1, "ambiguous saved WANDS rerank bootstrap")
            rec = recs[0]
            _require(abs(float(comparisons[key]["delta"]) - float(rec["mean_diff"])) <= 1e-12,
                     f"saved WANDS rerank interval differs: {metric}@{k}")
            _require(abs(float(comparisons[key]["low"]) - float(rec["ci_low"])) <= 1e-12
                     and abs(float(comparisons[key]["high"]) - float(rec["ci_high"])) <= 1e-12,
                     f"saved WANDS rerank CI differs: {metric}@{k}")
            checked += 1
        return "wands_rerank_ce20_vs_dense" if checked else None
    if left_stored["reader"] == "wands_hybrid":
        if {left_stored["method"], right_stored["method"]} != {"bm25", "dense"}:
            return None
        method = "dense" if right_stored["method"] == "dense" else "bm25"
        reference = "bm25" if method == "dense" else "dense"
        # Ориентация сохраняется: right - left.
        if left_stored["method"] != reference:
            return None
        boot = left_stored["run"].bootstrap.get("comparisons", [])
        checked = 0
        for metric, k in (("recall", 10), ("recall", 100), ("mrr", 10), ("judged", 10)):
            key = ("recall_10" if metric == "recall" and k == 10 else
                   "recall_100" if metric == "recall" else
                   "mrr_10" if metric == "mrr" else "judged_10")
            recs = [
                r for r in boot
                if r.get("method") == method and r.get("reference") == reference
                and r.get("metric") == metric and int(r.get("k", -1)) == k
            ]
            if not recs:
                continue
            _require(len(recs) == 1, "ambiguous saved WANDS bootstrap")
            rec = recs[0]
            _require(abs(float(comparisons[key]["delta"]) - float(rec["mean_diff"])) <= 1e-12,
                     f"saved WANDS interval differs: {metric}@{k}")
            _require(abs(float(comparisons[key]["low"]) - float(rec["ci_low"])) <= 1e-12
                     and abs(float(comparisons[key]["high"]) - float(rec["ci_high"])) <= 1e-12,
                     f"saved WANDS CI differs: {metric}@{k}")
            if "n_common" in rec:
                _require(int(rec["n_common"]) == int(comparisons[key]["n_pairs"]),
                         f"saved WANDS n_common differs: {metric}@{k}")
            checked += 1
        return "wands_hybrid_dense_vs_bm25" if checked else None
    if left_stored["reader"] == "wands_rerank":
        if not (left_stored["source"] == "dense" and right_stored["source"] == "dense"):
            return None
        method = right_stored["method"]
        reference = left_stored["method"]
        if reference != "dense":
            return None
        boot = left_stored["run"].bootstrap.get("comparisons", [])
        checked = 0
        for metric, k in (("recall", 10), ("recall", 100), ("mrr", 10), ("judged", 10)):
            key = ("recall_10" if metric == "recall" and k == 10 else
                   "recall_100" if metric == "recall" else
                   "mrr_10" if metric == "mrr" else "judged_10")
            recs = [
                r for r in boot
                if r.get("method") == method and r.get("reference") == reference
                and r.get("source") == "dense" and r.get("metric") == metric
                and int(r.get("k", -1)) == k
            ]
            if not recs:
                continue
            _require(len(recs) == 1, "ambiguous saved WANDS rerank bootstrap")
            rec = recs[0]
            _require(abs(float(comparisons[key]["delta"]) - float(rec["mean_diff"])) <= 1e-12,
                     f"saved WANDS rerank interval differs: {metric}@{k}")
            _require(abs(float(comparisons[key]["low"]) - float(rec["ci_low"])) <= 1e-12
                     and abs(float(comparisons[key]["high"]) - float(rec["ci_high"])) <= 1e-12,
                     f"saved WANDS rerank CI differs: {metric}@{k}")
            checked += 1
        return "wands_rerank_ce20_vs_dense" if checked else None
    return None


def _input_roots(chains: dict) -> list[Path]:
    roots: set[Path] = set()
    for chain in chains.values():
        roots.add(Path(chain["run_dir"]))
        if chain.get("hybrid_run_dir"):
            roots.add(Path(chain["hybrid_run_dir"]))
        if chain["reader"] == "wands_rerank":
            meta_path = Path(chain["run_dir"]) / "metadata.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    ref = meta.get("hybrid_reference", {}).get("benchmark_run")
                    if ref:
                        roots.add(Path(str(ref).replace("\\", "/")))
                except Exception:
                    pass
    return sorted(roots)


def _snapshot_tree(roots: list[Path]) -> dict[str, dict]:
    snapshot: dict[str, dict] = {}
    for root in sorted({Path(r).resolve() for r in roots}):
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file():
                snapshot[str(path)] = {
                    "size": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
    return snapshot


def _stage_costs(chains_meta: dict, cache: InputCache) -> dict:
    costs = {}
    for key, info in chains_meta.items():
        costs[key] = info
    return costs


def _render_report(rows: list[dict], comparisons: list[dict], manifest: dict) -> str:
    lines = [
        "# Benchmark B/C: сравнение готовых цепочек (13a)",
        "",
        "Только train-части; test обеих задач закрыт. Интервалы описательные, "
        f"bootstrap {manifest['bootstrap']['n']} повторов, seed {manifest['bootstrap']['seed']}. "
        "Общий рейтинг поиска и рекомендаций не строится.",
        "",
        "## RetailRocket personal (train)",
        "",
        "| Дата | Цепочка | Recall@10 | Recall@100 | MRR@10 | n_scored |",
        "|---|---|---:|---:|---:|---:|",
    ]
    def fmt(v, digits=6):
        if v is None:
            return "—"
        return f"{float(v):.{digits}f}"
    personal = [r for r in rows if r["task"] == "personal" and r["protocol"] == "main"]
    for r in sorted(personal, key=lambda x: (x["date"], x["chain"])):
        lines.append(
            f"| {r['date']} | {r['chain']} | {fmt(r['recall_10'])} | "
            f"{fmt(r['recall_100'])} | {fmt(r['mrr_10'])} | {fmt(r['n_scored'], 0)} |"
        )
    lines += ["", "Диагностический протокол новых целей (отдельно, не в основной таблице):", "",
              "| Дата | Цепочка | Recall@10 | Recall@100 | MRR@10 | n_scored |",
              "|---|---|---:|---:|---:|---:|"]
    novel = [r for r in rows if r["task"] == "personal" and r["protocol"] == "novel"]
    for r in sorted(novel, key=lambda x: (x["date"], x["chain"])):
        lines.append(
            f"| {r['date']} | {r['chain']} | {fmt(r['recall_10'])} | "
            f"{fmt(r['recall_100'])} | {fmt(r['mrr_10'])} | {fmt(r['n_scored'], 0)} |"
        )
    breakdowns = {}
    for c in comparisons:
        for side in ("left", "right"):
            bd = (c.get("breakdown") or {}).get(side)
            if bd and bd.get("subgroups"):
                breakdowns[(c[side], c["date"])] = bd["subgroups"]
    if breakdowns:
        lines += [
            "", "### Подгруппы истории и целей (RetailRocket)",
            "",
            "| Дата | Цепочка | История 1–2 R10/R100 | История 3+ R10/R100 | Новые цели R10/R100 | Повторные цели R10/R100 |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for (chain, date), groups in sorted(breakdowns.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            def pair(name):
                g = groups.get(name)
                if not g:
                    return "—"
                return f"{fmt(g.get('recall_10'))}/{fmt(g.get('recall_100'))}"
            lines.append(
                f"| {date} | {chain} | {pair('history_1_2')} | {pair('history_3plus')} "
                f"| {pair('novel_targets')} | {pair('repeat_targets')} |"
            )
    lines += ["", "## WANDS поиск (train, full_catalog)", "",
              "| Цепочка | Recall@10 | Recall@100 | MRR@10 | Judged@10 | n_scored |",
              "|---|---:|---:|---:|---:|---:|"]
    search_rows = [r for r in rows if r["task"] == "search"]
    for r in sorted(search_rows, key=lambda x: x["chain"]):
        if r["status"] != "ok":
            lines.append(f"| {r['chain']} | — | — | — | — | — |")
        else:
            lines.append(
                f"| {r['chain']} | {fmt(r['recall_10'])} | {fmt(r['recall_100'])} | "
                f"{fmt(r['mrr_10'])} | {fmt(r['judged_10'])} | {r['n_scored']} |"
            )
    for c in sorted(comparisons, key=lambda x: (x["date"], x["pair"])):
        if c["task"] != "search" or c["availability"] != "ok":
            continue
        j = (c.get("metrics") or {}).get("judged_10")
        if j and j.get("n_left_scored") != j.get("n_right_scored"):
            lines += [
                "",
                f"WANDS judged@10 для `{c['pair']}`: scored слева/справа "
                f"{j.get('n_left_scored')}/{j.get('n_right_scored')}; парное сравнение "
                f"идёт по пересечению {j.get('n_pairs')} scored-запросов, поэтому "
                "denominators различаются и указаны явно.",
            ]
    lines += ["", "## Парные изменения (right − left)", "",
              "| Benchmark | Пара | Дата | Метрика | Δ | 95% CI | W/T/L | n_pairs |",
              "|---|---|---|---|---:|---|---|---:|"]
    for c in comparisons:
        if c["availability"] != "ok":
            lines.append(
                f"| {c['benchmark']} | {c['pair']} | {c['date']} | — | — | — | — | — |"
            )
            continue
        for metric in ("recall_10", "recall_100", "mrr_10", "judged_10"):
            m = c["metrics"].get(metric)
            if not m:
                continue
            lines.append(
                f"| {c['benchmark']} | {c['pair']} | {c['date']} | {metric} | "
                f"{fmt(m['delta'])} | [{fmt(m['low'])}, {fmt(m['high'])}] | "
                f"{m['wins']}/{m['ties']}/{m['losses']} | {m['n_pairs']} |"
            )
    by_pair = {c["pair"]: c for c in comparisons if c["availability"] == "ok"}
    if "wands_bm25_to_dense" in by_pair and "wands_dense_to_ce20" in by_pair:
        bd = by_pair["wands_bm25_to_dense"]["metrics"]
        ce = by_pair["wands_dense_to_ce20"]["metrics"]
        lines += [
            "",
            "WANDS: переход BM25 → dense меняет источник и отбор (Recall@100 "
            f"{fmt(bd['recall_100']['delta'])}, MRR@10 {fmt(bd['mrr_10']['delta'])}, "
            f"Judged@10 {fmt(bd['judged_10']['delta'])}); dense → dense+CE20 "
            "переставляет тот же фиксированный список (Recall@100 "
            f"{fmt(ce['recall_100']['delta'])}, Recall@10 {fmt(ce['recall_10']['delta'])}, "
            f"MRR@10 {fmt(ce['mrr_10']['delta'])}, Judged@10 {fmt(ce['judged_10']['delta'])}). "
            "Вклад CE20 относится к порядку и доле оценённых товаров, а не к смене источника.",
        ]
    lines += ["", "## Появившиеся/потерянные позитивы и первое попадание", ""]
    for c in comparisons:
        if c["availability"] != "ok" or not c.get("explanation"):
            continue
        e = c["explanation"]
        lines.append(
            f"- **{c['pair']} · {c['date']}**: позитивных пар слева/справа "
            f"{e['positive_pairs_left']}/{e['positive_pairs_right']}, появилось "
            f"{e['appeared_positive_pairs']}, потеряно {e['lost_positive_pairs']}; "
            f"первое попадание: лучше {e['first_hit_improved']}, хуже "
            f"{e['first_hit_worsened']}, появилось {e['first_hit_new']}, "
            f"потеряно {e['first_hit_lost']}, без изменений {e['first_hit_unchanged']}."
        )
    lines += ["", "Подгруппы истории 1–2 / 3+ и новые/повторные цели сохранены в "
              "`comparisons.json` в полях `breakdown` для каждой пары.", "",
              "## Стоимость и ограничения", ""]
    for item in manifest.get("cost_notes", []):
        lines.append(f"- {item}")
    lines += [
        "- Точные тайминги чтения/проверок и сравнения сохранены в `manifest.json`; "
        "результаты (summary.csv, comparisons.json, per_request.parquet, report.md) детерминированы.",
        "- Нет отдельного измерения: per-chain Retrieval personal на шесть источников; "
        "per-date оценка personal; per-chain/per-depth CE-скоринг WANDS; p95 задержки BM25; "
        "стоимость кеша/инференса; пиковая память относится ко всему процессу запуска-источника.",
        "- Batch-время не является p95 задержки. Внешние модели при сравнении не импортировались, "
        "повторный fit и сетевые запросы не выполнялись.",
        "",
    ]
    return "\n".join(lines)


def _write_outputs(
    staging: Path,
    rows: list[dict],
    comparisons: list[dict],
    per_requests: list[pl.DataFrame],
    manifest: dict,
) -> None:
    sorted_rows = sorted(
        rows, key=lambda r: (r["task"], r["date"], r["protocol"], r["chain"])
    )
    with (staging / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in sorted_rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k))
                             for k in SUMMARY_COLUMNS})
    sorted_comparisons = sorted(
        comparisons, key=lambda c: (c["task"], c["date"], c["pair"], c["benchmark"])
    )
    (staging / "comparisons.json").write_text(
        json.dumps({"metadata": manifest["comparison_metadata"],
                    "comparisons": sorted_comparisons},
                   indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    frames = [
        f.select(PER_REQUEST_COLUMNS)
        for f in per_requests if f is not None and f.height
    ]
    if frames:
        compact = pl.concat(frames, how="vertical").select(PER_REQUEST_COLUMNS)
        compact = compact.sort(
            ["task", "date", "protocol", "chain", "request_id"]
        )
    else:
        compact = pl.DataFrame(schema={c: pl.String for c in PER_REQUEST_COLUMNS})
    compact.write_parquet(staging / "per_request.parquet")
    report = _render_report(sorted_rows, sorted_comparisons, manifest)
    (staging / "report.md").write_text(report, encoding="utf-8")
    out_checks = {
        name: sha256_file(staging / name)
        for name in ("summary.csv", "comparisons.json", "per_request.parquet", "report.md")
    }
    manifest = dict(manifest)
    manifest["output_checksums"] = out_checks
    manifest["outputs"] = {
        "summary.csv": {"rows": len(sorted_rows)},
        "comparisons.json": {"pairs": len(sorted_comparisons)},
        "per_request.parquet": {"rows": int(compact.height)},
        "report.md": {"bytes": (staging / "report.md").stat().st_size},
    }
    row_key = lambda r: (r["task"], r["date"], r["protocol"], r["chain"])
    comparison_key = lambda c: (c["task"], c["date"], c["pair"], c["benchmark"])
    manifest["results_sorted"] = (
        sorted_rows == sorted(sorted_rows, key=row_key)
        and sorted_comparisons == sorted(sorted_comparisons, key=comparison_key)
    )
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def run_compare(cfg, *, stage: str = "compare", output_dir: str | Path | None = None) -> dict:
    if stage != "compare":
        raise ValueError("compare profile supports only --stage compare")
    from main import load_config

    normalized = validate_compare_config(OmegaConf.to_container(cfg, resolve=True))
    debug = normalized["debug"]
    cache = InputCache()
    t_start = time.perf_counter()
    # Загрузка и проверка входов кешируются; время чтения учитывается отдельно.
    chains = normalized["chains"]
    pairs = normalized["pairs"]
    input_roots = _input_roots(chains)
    t_snap = time.perf_counter()
    before_inputs = _snapshot_tree(input_roots)
    cache.timings["read_check_sec"] += time.perf_counter() - t_snap
    rows, per_frames, breakdown_map, stored_map = [], [], {}, {}
    chain_read = {}
    for name in sorted(chains):
        chain = chains[name]
        if chain["reader"] == "personal":
            run = load_personal_run(
                chain["run_dir"], cache=cache, expected_debug=debug,
                expected_budget=chain["budget"],
            )
            chain_read[name] = {"run_dir": chain["run_dir"], "reader": "personal"}
            for date in chain["dates"]:
                row, wide, breakdown, stored = _personal_row(run, chain, date, cache)
                rows.append(row)
                breakdown_map[(name, date)] = breakdown
                stored_map[(name, date)] = stored
                if wide is not None:
                    per_frames.append(wide.with_columns(
                        pl.lit(chain["benchmark"]).alias("benchmark"),
                        pl.lit(chain["task"]).alias("task"),
                        pl.lit(date).alias("date"),
                        pl.lit(chain["protocol"]).alias("protocol"),
                        pl.lit(name).alias("chain"),
                    ))
        else:
            row, wide, breakdown, stored = _wands_row(chain, cache, debug=debug)
            chain_read[name] = {"run_dir": chain["run_dir"], "reader": chain["reader"]}
            date = "train"
            rows.append(row)
            breakdown_map[(name, date)] = breakdown
            stored_map[(name, date)] = stored
            per_frames.append(wide.with_columns(
                pl.lit(chain["benchmark"]).alias("benchmark"),
                pl.lit(chain["task"]).alias("task"),
                pl.lit(date).alias("date"),
                pl.lit(chain["protocol"]).alias("protocol"),
                pl.lit(name).alias("chain"),
            ))
    row_index = {(r["chain"], r["date"]): r for r in rows}
    wide_index = {}
    for frame in per_frames:
        key = (frame["chain"][0], frame["date"][0])
        wide_index[key] = frame
    t_after_read = time.perf_counter()
    comparisons = []
    reproduction = []
    explanation_sec = 0.0
    for pair in pairs:
        left_chain = chains[pair["left"]]
        right_chain = chains[pair["right"]]
        for date in pair["dates"]:
            left_row = row_index[(pair["left"], date)]
            right_row = row_index[(pair["right"], date)]
            entry = {
                "benchmark": pair["benchmark"], "pair": pair["name"],
                "task": pair["task"], "date": date, "protocol": pair["protocol"],
                "left": pair["left"], "right": pair["right"],
                "left_run_id": left_row.get("run_id"),
                "right_run_id": right_row.get("run_id"),
                "fixed_candidates": pair["fixed_candidates"],
                "availability": "ok",
                "missing_chains": [],
                "metrics": None,
                "breakdown": {
                    "left": breakdown_map.get((pair["left"], date)),
                    "right": breakdown_map.get((pair["right"], date)),
                },
                "explanation": None,
                "reproduction_check": None,
            }
            missing = [
                side for side, row in (("left", left_row), ("right", right_row))
                if row["status"] != "ok"
            ]
            if missing:
                entry["availability"] = "missing"
                entry["missing_chains"] = missing
                entry["note"] = "measurement absent; no comparison computed"
                comparisons.append(entry)
                continue
            _require(left_row["task"] == right_row["task"] == pair["task"],
                     "task mismatch in pair")
            _require(left_row["protocol"] == right_row["protocol"] == pair["protocol"],
                     "protocol mismatch in pair")
            _require(left_row["debug"] == right_row["debug"],
                     "debug mismatch in pair")
            _require(left_row["test_used"] is False and right_row["test_used"] is False,
                     "test_used must be false")
            left_stored = stored_map[(pair["left"], date)]
            right_stored = stored_map[(pair["right"], date)]
            if pair["fixed_candidates"]:
                t_exp = time.perf_counter()
                _check_fixed_candidates(left_stored, right_stored, cache)
                explanation_sec += time.perf_counter() - t_exp
            if left_row["reader"] == "personal":
                metrics = _compare_wide_personal(
                    wide_index[(pair["left"], date)],
                    wide_index[(pair["right"], date)],
                    n_boot=normalized["bootstrap_n"],
                    seed=normalized["bootstrap_seed"],
                )
                if pair["fixed_candidates"]:
                    lw = wide_index[(pair["left"], date)]
                    rw = wide_index[(pair["right"], date)]
                    joined = lw.join(rw, on="request_id", how="inner", suffix="_r")
                    _require(joined.filter(
                        (pl.col("status_recall_100") != pl.col("status_recall_100_r"))
                        | ((pl.col("status_recall_100") == "scored")
                           & ((pl.col("recall_100") - pl.col("recall_100_r")).abs() > 1e-15))
                    ).is_empty(),
                    "Recall@100 changed on a request when reordering the same fixed list")
            else:
                metrics = _compare_wide_wands(
                    wide_index[(pair["left"], date)],
                    wide_index[(pair["right"], date)],
                    n_boot=normalized["bootstrap_n"],
                    seed=normalized["bootstrap_seed"],
                )
            entry["metrics"] = metrics
            t_exp = time.perf_counter()
            entry["explanation"] = _pair_explanation(left_stored, right_stored, cache)
            explanation_sec += time.perf_counter() - t_exp
            rep = (
                _reproduce_personal_saved(metrics, left_stored, right_stored)
                if left_row["reader"] == "personal"
                else _reproduce_wands_saved(metrics, left_stored, right_stored)
            )
            if rep:
                entry["reproduction_check"] = rep
                reproduction.append({"pair": pair["name"], "date": date, "check": rep})
            comparisons.append(entry)
    # Входные метаданные и общие затраты для manifest.
    inputs = {}
    for name, chain in chains.items():
        run_dir = Path(chain["run_dir"])
        meta_path = run_dir / "metadata.json"
        key = str(run_dir.resolve())
        if key not in inputs:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            timings = meta.get("timings", {})
            inputs[key] = {
                "run_dir": str(run_dir), "reader": chain["reader"],
                "metadata_sha256": cache.file_sha(meta_path),
                "run_id": meta.get("run_id"),
                "code_version": meta.get("code_version"),
                "debug": meta.get("debug"),
                "test_used": meta.get("test_used"),
                "peak_memory_bytes": meta.get("peak_memory_bytes"),
                "peak_memory_unit": "bytes",
                "timings": timings,
                "stage_costs": {
                    k: v for k, v in timings.items()
                    if isinstance(v, (int, float, dict))
                },
                "artifact_bytes": sum(
                    p.stat().st_size for p in run_dir.rglob("*") if p.is_file()
                ),
            }
    # Отдельные timing-поля личного запуска для прозрачности.
    stage_costs = {}
    for key, info in inputs.items():
        meta = json.loads(
            (Path(info["run_dir"]) / "metadata.json").read_text(encoding="utf-8")
        )
        stage_costs[key] = {
            "run_id": info["run_id"],
            "timings": meta.get("timings", {}),
            "als_per_slice": {
                tag: v.get("timings") for tag, v in meta.get("als", {}).items()
            } if "als" in meta else {},
            "retrieval_per_slice": {
                tag: v.get("timings") for tag, v in meta.get("retrieval", {}).items()
            } if "retrieval" in meta else {},
            "features_per_slice": {
                tag: v.get("timings") for tag, v in meta.get("features", {}).items()
            } if "features" in meta else {},
            "note": "timings are shared across sources; per-chain attribution not measured",
        }
    t_snap = time.perf_counter()
    after_inputs = _snapshot_tree(input_roots)
    cache.timings["read_check_sec"] += time.perf_counter() - t_snap
    if before_inputs != after_inputs:
        changed = sorted(
            key for key in set(before_inputs) | set(after_inputs)
            if before_inputs.get(key) != after_inputs.get(key)
        )
        raise ArtifactError(
            "input files changed during comparison: " + ", ".join(changed[:5])
        )
    t_compare_done = time.perf_counter()
    manifest = {
        "tool": "ranking-pipeline compare",
        "code_version": _git_head(),
        "versions": _versions(),
        "run_id": normalized["run_id"],
        "bootstrap": {"n": normalized["bootstrap_n"], "seed": normalized["bootstrap_seed"]},
        "general": {"seed": int(cfg.general.seed), "debug": debug},
        "config_snapshot": normalized,
        "inputs": inputs,
        "stage_costs": stage_costs,
        "reproduction_checks": reproduction,
        "comparison_metadata": {
            "task_separated": True,
            "protocols_separated": True,
            "test_used": False,
            "bootstrap_n": normalized["bootstrap_n"],
            "bootstrap_seed": normalized["bootstrap_seed"],
            "directions": "delta = right - left",
        },
        "inputs_unchanged": True,
        "input_unchanged": True,
        "input_files_snapshotted": len(before_inputs),
        "cost_notes": [
            "Personal: ALS fit/serialize и retrieve/evaluate измерены общими этапами; "
            "общий retrieve на шесть источников не приписывается отдельным цепочкам.",
            "WANDS: BM25/ dense имеют раздельные build/retrieve timings в metadata; "
            "retrieve включает train+validation batch, а dense p95 — отдельное "
            "измерение одиночных train-запросов.",
            "WANDS CE: score_sec/rerank_sec общие для источников и глубин; "
            "отдельного измерения dense:N=20 нет.",
            "WANDS judged@10: denominators BM25/dense различаются (286/288 scored); "
            "парное сравнение judged@10 идёт по пересечению scored-запросов.",
            "read_check_sec включает чтение/проверки входов и SHA-256 снимков до/после; "
            "разбор кандидатов для объяснений и fixed-check учитывается в explanation_sec "
            "и входит в compare_write_sec.",
        ],
        "timings": {
            "read_check_sec": float(cache.timings["read_check_sec"]),
            "explanation_sec": float(explanation_sec),
            "compare_write_sec": float(t_compare_done - t_after_read),
            "total_sec": float(time.perf_counter() - t_start),
            "files_hashed": int(cache.timings["files_hashed"]),
        },
        "test_used": False,
        "limitations": [
            "13a uses saved train artifacts only; validation and test are not run.",
            "No heavy models imported; no fit, network, or input directory writes.",
            "Costs are independent stage timings where available; per-chain gaps are marked.",
        ],
    }
    target_root = (
        Path(output_dir)
        if output_dir is not None
        else Path(normalized["output_root"]) / normalized["run_id"]
    )
    if target_root.exists() or target_root.is_symlink():
        raise FileExistsError(f"compare output already exists: {target_root}")
    target_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".compare-staging-", dir=target_root.parent))
    try:
        _write_outputs(staging, rows, comparisons, per_frames, manifest)
        if target_root.exists() or target_root.is_symlink():
            raise FileExistsError(f"compare output already exists: {target_root}")
        staging.rename(target_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "output_dir": target_root,
        "rows": len(rows),
        "comparisons": len(comparisons),
        "manifest": json.loads((target_root / "manifest.json").read_text(encoding="utf-8")),
    }


__all__ = ["validate_compare_config", "run_compare"]
