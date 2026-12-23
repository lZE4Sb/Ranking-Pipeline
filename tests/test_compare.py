"""Тесты сравнения готовых цепочек (13a): валидация, подмена и фиксированные списки."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from src.compare.pipeline import (
    _check_fixed_candidates,
    _compare_wide_personal,
    _compare_wide_wands,
    run_compare,
    validate_compare_config,
)
from src.compare.reader import (
    ArtifactError,
    WANDS_CANDIDATE_COLUMNS,
    WANDS_LABELS,
    frame_checksum,
    load_wands_hybrid,
    load_wands_rerank,
    sha256_file,
    stable_metadata_hash,
    wands_chain_metrics,
    InputCache,
)
from src.personal.pipeline import run_personal
from tests.test_personal import _pcfg
from tests.test_personal_ranking import _model_cfg, _two_train_slices


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _refresh_personal_checksums(run_dir: Path) -> None:
    meta_path = run_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    checks = {}
    for path in run_dir.rglob("*"):
        if path.is_file() and path != meta_path:
            checks[path.relative_to(run_dir).as_posix()] = sha256_file(path)
    meta["artifact_checksums"] = checks
    for tag in meta["slices"]:
        meta["evaluation"]["reports"][tag] = {
            name: sha256_file(run_dir / tag / name)
            for name in ("metrics.json", "summary.json", "per_request.parquet")
        }
        ranked = run_dir / tag / "ranked_candidates.parquet"
        if ranked.is_file() and tag in meta.get("apply", {}):
            meta["apply"][tag]["sha256"] = sha256_file(ranked)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def _wands_summary_records(predictions, judgments, ids, catalog_size, method):
    row, _, metrics = wands_chain_metrics(
        ids, predictions, judgments, catalog_size,
        benchmark="B", task="search", date="train", protocol="full_catalog",
        chain=method, budget=100,
    )
    records = []
    for metric, k, key in (("recall", 10, "recall_10"), ("recall", 100, "recall_100"),
                           ("mrr", 10, "mrr_10"), ("judged", 10, "judged_10")):
        if metric == "recall":
            n_total = metrics[f"n_recall{k}_total"]
            n_scored = metrics[f"n_recall{k}_scored"]
            exclusions = metrics[f"exclusions_recall{k}"]
            min_label = 2
        elif metric == "mrr":
            n_total = metrics["n_mrr_total"]
            n_scored = metrics["n_mrr_scored"]
            exclusions = metrics["exclusions_mrr"]
            min_label = 2
        else:
            n_total = metrics["n_judged_total"]
            n_scored = metrics["n_judged_scored"]
            exclusions = metrics["exclusions_judged"]
            min_label = None
        records.append({
            "slice": "train", "protocol": "full_catalog", "method": method,
            "source": method, "depth": None, "variant": "control",
            "metric": metric, "k": k, "min_label": min_label,
            "value": metrics[key], "n_total": n_total, "n_scored": n_scored,
            "exclusions": exclusions, "diagnostics": {},
        })
    return records, metrics


def _build_wands_fixtures(tmp_path: Path):
    hybrid_dir = tmp_path / "wands_hybrid"
    rerank_dir = tmp_path / "wands_rerank"
    benchmark_dir = tmp_path / "benchmark_ref"
    hybrid_dir.mkdir()
    rerank_dir.mkdir()
    benchmark_dir.mkdir()
    requests = pl.DataFrame({
        "request_id": ["0", "1", "2"],
        "query_text": ["q0", "q1", "q2"],
    })
    catalog = pl.DataFrame({
        "item_id": ["i0", "i1", "i2", "i3", "i4", "i5"],
        "title": ["t0", "t1", "t2", "t3", "t4", "t5"],
    })
    judgments = pl.DataFrame({
        "request_id": ["0", "0", "1", "2"],
        "item_id": ["i0", "i1", "i2", "i3"],
        "label": [2, 1, 2, 2],
    })
    bm25 = pl.DataFrame([
        ["0", "i0", "bm25", 5.0, 1], ["0", "i4", "bm25", 4.0, 2],
        ["1", "i4", "bm25", 3.0, 1],
    ], schema=WANDS_CANDIDATE_COLUMNS, orient="row")
    dense = pl.DataFrame([
        ["0", "i1", "dense", 0.9, 1], ["0", "i0", "dense", 0.8, 2],
        ["0", "i4", "dense", 0.7, 3],
        ["1", "i2", "dense", 0.9, 1], ["1", "i4", "dense", 0.8, 2],
        ["2", "i3", "dense", 0.9, 1], ["2", "i4", "dense", 0.8, 2],
    ], schema=WANDS_CANDIDATE_COLUMNS, orient="row")
    requests.write_parquet(hybrid_dir / "requests_train.parquet")
    catalog.write_parquet(hybrid_dir / "catalog_texts.parquet")
    judgments.write_parquet(hybrid_dir / "judgments_train.parquet")
    bm25.write_parquet(hybrid_dir / "bm25_train.parquet")
    dense.write_parquet(hybrid_dir / "dense_train.parquet")

    def pred(frame):
        return frame.select(
            "request_id", "item_id",
            (-pl.col("source_rank").cast(pl.Float64)).alias("score"),
            pl.col("source_rank").alias("rank"),
        )

    records = []
    for method, frame in (("bm25", bm25), ("dense", dense)):
        recs, _ = _wands_summary_records(
            pred(frame), judgments, ["0", "1", "2"], catalog.height, method
        )
        records.extend(recs)
    _write_json(hybrid_dir / "train_bootstrap.json", {"comparisons": []})
    pl.DataFrame({"request_id": ["0"], "value": [1.0]}).write_parquet(
        hybrid_dir / "train_per_request.parquet"
    )
    pl.DataFrame({"method": ["bm25"], "value": [1.0]}).write_parquet(
        hybrid_dir / "train_table.parquet"
    )
    train_summary = {
        "metadata": {"run_id": "wands_fixture", "split_id": "split1",
                     "debug": False, "test_used": False},
        "records": records,
    }
    _write_json(hybrid_dir / "train_summary.json", train_summary)
    report_sha = {
        name: sha256_file(hybrid_dir / name)
        for name in ("train_summary.json", "train_bootstrap.json",
                     "train_per_request.parquet", "train_table.parquet")
    }
    hybrid_meta = {
        "run_id": "wands_fixture", "debug": False, "format_version": 1,
        "adapter": "wands", "task": "search", "source_mode": "pinned",
        "split_id": "split1", "test_used": False, "test_requests_encoded": 0,
        "hybrid_config": {
            "seed": 42, "debug": False,
            "data": {"adapter": "wands", "task": "search",
                     "labels": WANDS_LABELS, "debug": False},
            "retrieval": {"name": "bm25", "method": "lucene", "k": 100},
            "metrics": {"ks": [10, 100], "min_label": 2,
                        "protocols": {"full_catalog": ["recall", "mrr", "judged"]}},
        },
        "checksums": {
            "requests_train_sha256": frame_checksum(requests, ["request_id", "query_text"]),
            "catalog_texts_sha256": frame_checksum(catalog, ["item_id", "title"]),
            "judgments_train_sha256": frame_checksum(judgments, ["request_id", "item_id", "label"]),
        },
        "candidate_checksums": {
            "bm25_train_sha256": frame_checksum(bm25, WANDS_CANDIDATE_COLUMNS),
            "dense_train_sha256": frame_checksum(dense, WANDS_CANDIDATE_COLUMNS),
        },
        "evaluation": {"test_used": False, "report_sha256": report_sha},
        "timings": {
            "bm25_build_index_sec": 0.1, "bm25_retrieve_sec": 0.2,
            "dense_build_index_sec": 0.3, "dense_retrieve_sec": 0.4,
            "generation": {"generation_total_sec": 1.0},
            "dense_search_latency_train": {"p50_sec": 0.01, "p95_sec": 0.02},
        },
        "peak_memory_bytes": 1024,
    }
    _write_json(hybrid_dir / "metadata.json", hybrid_meta)

    # Rerank: dense top list переставлен (те же ID), плюс лишний i5 в depth 20.
    rerank_rows = []
    for rid in ("0", "1", "2"):
        items = dense.filter(pl.col("request_id") == rid).sort("source_rank")
        ordered = list(reversed(items["item_id"].to_list()))
        for rank, item in enumerate(ordered, start=1):
            rerank_rows.append({
                "protocol": "full_catalog", "split": "train", "source": "dense",
                "depth": 20, "request_id": rid, "item_id": item,
                "source_rank": rank, "source_score": 1.0, "ce_logit": 0.1,
                "final_rank": rank, "was_reranked": True,
            })
    reranked = pl.DataFrame(rerank_rows)
    reranked.write_parquet(rerank_dir / "reranked_full_catalog_train.parquet")
    rerank_pred = reranked.select(
        "request_id", "item_id",
        (-pl.col("final_rank").cast(pl.Float64)).alias("score"),
        pl.col("final_rank").alias("rank"),
    )
    r_recs, _ = _wands_summary_records(
        rerank_pred, judgments, ["0", "1", "2"], catalog.height, "dense:N=20"
    )
    for rec in r_recs:
        rec["source"] = "dense"
        rec["depth"] = 20
        rec["variant"] = "rerank_N=20"
    _write_json(rerank_dir / "full_catalog_bootstrap.json", {"comparisons": []})
    pl.DataFrame({"request_id": ["0"], "value": [1.0]}).write_parquet(
        rerank_dir / "full_catalog_per_request.parquet"
    )
    pl.DataFrame({"method": ["dense:N=20"], "value": [1.0]}).write_parquet(
        rerank_dir / "full_catalog_table.parquet"
    )
    _write_json(rerank_dir / "full_catalog_summary.json", {
        "metadata": {"run_id": "rerank_fixture", "split_id": "split1",
                     "debug": False, "test_used": False},
        "records": r_recs,
    })
    rerank_reports = {
        name: sha256_file(rerank_dir / name)
        for name in ("full_catalog_summary.json", "full_catalog_bootstrap.json",
                     "full_catalog_per_request.parquet", "full_catalog_table.parquet")
    }
    benchmark_meta = {"run_id": "benchmark_fixture", "test_used": False}
    _write_json(benchmark_dir / "metadata.json", benchmark_meta)
    input_checks = {}
    for rel, path in [
        ("hybrid/requests_train.parquet", hybrid_dir / "requests_train.parquet"),
        ("hybrid/judgments_train.parquet", hybrid_dir / "judgments_train.parquet"),
        ("hybrid/catalog_texts.parquet", hybrid_dir / "catalog_texts.parquet"),
        ("hybrid/bm25_train.parquet", hybrid_dir / "bm25_train.parquet"),
        ("hybrid/dense_train.parquet", hybrid_dir / "dense_train.parquet"),
        ("benchmark/metadata.json", benchmark_dir / "metadata.json"),
    ]:
        if rel == "benchmark/metadata.json":
            input_checks[rel] = stable_metadata_hash(benchmark_meta)
        else:
            input_checks[rel] = sha256_file(path)
    rerank_meta = {
        "run_id": "rerank_fixture", "debug": False, "format_version": 2,
        "adapter": "wands", "task": "search", "split_id": "split1",
        "test_used": False,
        "hybrid_reference": {
            "run_id": "wands_fixture", "hybrid_run": str(hybrid_dir),
            "benchmark_run": str(benchmark_dir),
            "metadata_sha256": stable_metadata_hash(hybrid_meta),
            "benchmark_metadata_sha256": stable_metadata_hash(benchmark_meta),
        },
        "model": {"model": "m", "revision": "r"},
        "rerank_config": {
            "seed": 42, "debug": False,
            "data": {"adapter": "wands", "task": "search",
                     "labels": WANDS_LABELS, "debug": False},
            "metrics": {"ks": [10, 100], "min_label": 2,
                        "protocols": {"full_catalog": ["recall", "mrr", "judged"]}},
            "rerank": {"splits": ["train"], "sources": ["dense"], "depths": [20]},
        },
        "score_input_checksums": input_checks,
        "evaluation_input_checksums": input_checks,
        "artifact_checksums": {
            "reranked_full_catalog_train.parquet": sha256_file(
                rerank_dir / "reranked_full_catalog_train.parquet"
            )
        },
        "reranked_checksums": {
            "reranked_full_catalog_train.parquet": sha256_file(
                rerank_dir / "reranked_full_catalog_train.parquet"
            )
        },
        "evaluation": {"test_used": False, "report_sha256": rerank_reports},
        "timings": {"score_sec": 1.0, "rerank_sec": 0.1},
        "peak_memory_bytes": 2048,
    }
    _write_json(rerank_dir / "metadata.json", rerank_meta)
    return hybrid_dir, rerank_dir


def _compare_cfg(tmp_path: Path, chains, pairs, run_id="cmp_test"):
    return OmegaConf.create({
        "general": {"seed": 42, "debug": False},
        "compare": {
            "output_root": str(tmp_path / "compare"),
            "run_id": run_id,
            "bootstrap_n": 10000,
            "bootstrap_seed": 42,
            "chains": chains,
            "pairs": pairs,
        },
    })


def _wands_chain_cfg(tmp_path: Path, hybrid_dir: Path, rerank_dir: Path):
    return [
        {"name": "bm25", "task": "search", "reader": "wands_hybrid",
         "run_dir": str(hybrid_dir), "method": "bm25",
         "protocol": "full_catalog", "dates": ["train"]},
        {"name": "dense", "task": "search", "reader": "wands_hybrid",
         "run_dir": str(hybrid_dir), "method": "dense",
         "protocol": "full_catalog", "dates": ["train"]},
        {"name": "dense_ce20", "task": "search", "reader": "wands_rerank",
         "run_dir": str(rerank_dir), "hybrid_run_dir": str(hybrid_dir),
         "source": "dense", "depth": 20, "model": "m", "revision": "r",
         "protocol": "full_catalog", "dates": ["train"]},
    ]


def test_compare_wands_reproduces_metrics_and_fixed_candidates(tmp_path):
    hybrid_dir, rerank_dir = _build_wands_fixtures(tmp_path)
    chains = _wands_chain_cfg(tmp_path, hybrid_dir, rerank_dir)
    pairs = [
        {"name": "bm25_to_dense", "benchmark": "C", "left": "bm25",
         "right": "dense", "dates": ["train"], "protocol": "full_catalog",
         "fixed_candidates": False},
        {"name": "dense_to_ce20", "benchmark": "C", "left": "dense",
         "right": "dense_ce20", "dates": ["train"], "protocol": "full_catalog",
         "fixed_candidates": True},
    ]
    cfg = _compare_cfg(tmp_path, chains, pairs)
    info = run_compare(cfg, stage="compare")
    out = info["output_dir"]
    for name in ("summary.csv", "comparisons.json", "per_request.parquet",
                 "manifest.json", "report.md"):
        assert (out / name).is_file()
    summary = pl.read_csv(out / "summary.csv")
    assert set(summary["chain"].to_list()) == {"bm25", "dense", "dense_ce20"}
    assert summary.filter(pl.col("chain") == "bm25")["n_empty_outputs"][0] == 1
    comparisons = json.loads((out / "comparisons.json").read_text())["comparisons"]
    ce = [c for c in comparisons if c["pair"] == "dense_to_ce20"][0]
    assert ce["metrics"]["recall_100"]["delta"] == 0
    assert ce["availability"] == "ok"
    assert ce["explanation"]["appeared_positive_pairs"] == 0
    # Повторный запуск в новый каталог стабилен по результатам.
    cfg2 = _compare_cfg(tmp_path, chains, pairs, run_id="cmp_test_2")
    info2 = run_compare(cfg2, stage="compare")
    for name in ("summary.csv", "comparisons.json", "per_request.parquet", "report.md"):
        assert (out / name).read_bytes() == (info2["output_dir"] / name).read_bytes()


def test_compare_personal_fixed_list_and_decisions(tmp_path):
    slices = _two_train_slices(tmp_path)
    cfg = _pcfg(tmp_path, slices, model=_model_cfg(), run_id="p_compare")
    info = run_personal(cfg, stage="all")
    run_dir = info["output_dir"]
    chains = [
        {"name": "recent", "task": "personal", "reader": "personal",
         "run_dir": str(run_dir), "source": "recent_then_pop",
         "protocol": "main", "dates": ["2015-08-10"]},
        {"name": "hybrid", "task": "personal", "reader": "personal",
         "run_dir": str(run_dir), "source": "hybrid",
         "protocol": "main", "dates": ["2015-08-10"]},
        {"name": "ranked", "task": "personal", "reader": "personal",
         "run_dir": str(run_dir), "source": "hybrid_ranked",
         "protocol": "main", "dates": ["2015-08-10"]},
    ]
    pairs = [
        {"name": "recent_to_hybrid", "benchmark": "C", "left": "recent",
         "right": "hybrid", "dates": ["2015-08-10"], "protocol": "main",
         "fixed_candidates": False},
        {"name": "hybrid_to_ranked", "benchmark": "C", "left": "hybrid",
         "right": "ranked", "dates": ["2015-08-10"], "protocol": "main",
         "fixed_candidates": True},
    ]
    compare_cfg = _compare_cfg(tmp_path, chains, pairs, run_id="cmp_personal")
    out = run_compare(compare_cfg, stage="compare")["output_dir"]
    comparisons = json.loads((out / "comparisons.json").read_text())["comparisons"]
    ranked = [c for c in comparisons if c["pair"] == "hybrid_to_ranked"][0]
    assert ranked["metrics"]["recall_100"]["delta"] == 0
    assert ranked["reproduction_check"] == "hybrid_ranked_vs_hybrid"
    assert ranked["breakdown"]["left"]["subgroups"]

    class FakeRun:
        def __init__(self, frame):
            self.frame = frame

        def candidates(self, date, source):
            return self.frame

    left_frame = pl.DataFrame({
        "request_id": ["q"], "item_id": ["i1"], "final_rank": [1]
    })
    right_frame = pl.DataFrame({
        "request_id": ["q"], "item_id": ["i2"], "final_rank": [1]
    })
    left_stored = {
        "reader": "personal", "date": "2015-08-10", "source": "hybrid",
        "run": FakeRun(left_frame),
    }
    right_stored = {
        "reader": "personal", "date": "2015-08-10", "source": "hybrid_ranked",
        "run": FakeRun(right_frame),
    }
    # Одинаковый Recall@100 при разных ID фиксированного списка не пропускается.
    with pytest.raises(ArtifactError, match="fixed candidate list changed"):
        _check_fixed_candidates(left_stored, right_stored, InputCache())


def test_compare_rejects_tamper_stale_lost_duplicate_and_budget(tmp_path):
    hybrid_dir, rerank_dir = _build_wands_fixtures(tmp_path)
    cache = InputCache()
    load_wands_hybrid(hybrid_dir, cache=cache)
    load_wands_rerank(rerank_dir, hybrid_dir, cache=cache, expected_model="m", expected_revision="r")
    # Порча входного файла.
    bad = tmp_path / "bad_hybrid"
    shutil.copytree(hybrid_dir, bad)
    dense = bad / "dense_train.parquet"
    dense.write_bytes(dense.read_bytes() + b"x")
    with pytest.raises(ArtifactError, match="checksum|frame|cannot read"):
        load_wands_hybrid(bad, cache=InputCache())
    # Устаревший отчёт.
    stale = tmp_path / "stale_hybrid"
    shutil.copytree(hybrid_dir, stale)
    summary_path = stale / "train_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["records"][0]["value"] = 0.0
    _write_json(summary_path, summary)
    with pytest.raises(ArtifactError, match="stale report"):
        load_wands_hybrid(stale, cache=InputCache())

    # Personal: потерянный запрос, дубликат, бюджет и подмена.
    slices = _two_train_slices(tmp_path)
    cfg = _pcfg(tmp_path, slices, model=_model_cfg(), run_id="p_tamper")
    run_dir = run_personal(cfg, stage="all")["output_dir"]
    from main import _validate_personal

    # Бюджет проверяется конфигом и метаданными.
    bad_chain = {
        "name": "bad_budget", "task": "personal", "reader": "personal",
        "run_dir": str(run_dir), "source": "hybrid", "protocol": "main",
        "dates": ["2015-08-10"], "budget": 50,
    }
    root = {
        "general": {"seed": 42, "debug": False},
        "compare": {"output_root": str(tmp_path / "c"), "run_id": "x",
                    "chains": [bad_chain], "pairs": []},
    }
    with pytest.raises(ArtifactError, match="budget"):
        validate_compare_config(root)

    tag = "2015-08-10_train"
    per_path = run_dir / tag / "per_request.parquet"
    original = per_path.read_bytes()
    per = pl.read_parquet(per_path)
    # Потерянный запрос (даже пустой) не должен проходить.
    dropped = per.filter(
        ~((pl.col("source") == "hybrid") & (pl.col("request_id") == per["request_id"][0]))
    )
    dropped.write_parquet(per_path)
    _refresh_personal_checksums(run_dir)
    with pytest.raises(ArtifactError, match="lost requests"):
        load_personal_run_safe(run_dir)
    # Дубликат строки.
    duplicated = pl.concat([per, per.head(1)], how="vertical")
    duplicated.write_parquet(per_path)
    _refresh_personal_checksums(run_dir)
    with pytest.raises(ArtifactError, match="duplicate per_request"):
        load_personal_run_safe(run_dir)
    per_path.write_bytes(original)
    _refresh_personal_checksums(run_dir)
    # Подмена файла без обновления хешей.
    cand = run_dir / tag / "candidates.parquet"
    cand.write_bytes(cand.read_bytes() + b"x")
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        load_personal_run_safe(run_dir)
    # Устаревший metadata без evaluation.
    meta_path = run_dir / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta.pop("evaluation", None)
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ArtifactError, match="evaluation block"):
        load_personal_run_safe(run_dir)


def load_personal_run_safe(run_dir: Path):
    from src.compare.reader import load_personal_run

    return load_personal_run(run_dir, cache=InputCache())


def test_compare_rejects_incompatible_configs_and_denominators(tmp_path):
    hybrid_dir, rerank_dir = _build_wands_fixtures(tmp_path)
    chains = _wands_chain_cfg(tmp_path, hybrid_dir, rerank_dir)
    # Разные протоколы/задачи в паре.
    bad_pairs = [
        {"name": "bad", "left": "bm25", "right": "dense", "dates": ["train"],
         "protocol": "judged_pool", "fixed_candidates": False}
    ]
    root = {
        "general": {"seed": 42, "debug": False},
        "compare": {"output_root": str(tmp_path / "c"), "run_id": "x",
                    "chains": chains, "pairs": bad_pairs},
    }
    with pytest.raises(ArtifactError, match="protocol"):
        validate_compare_config(root)
    # Validation-дата запрещена в 13a.
    bad_chain = [dict(chains[0], dates=["validation"])]
    root["compare"] = {"output_root": str(tmp_path / "c"), "run_id": "x",
                       "chains": bad_chain, "pairs": []}
    with pytest.raises(ArtifactError, match="dates"):
        validate_compare_config(root)
    # Контракт ручного варианта требует все поля.
    partial = [dict(chains[0], parent_run_id="old", change_reason="manual edit")]
    root["compare"] = {"output_root": str(tmp_path / "c"), "run_id": "x",
                       "chains": partial, "pairs": []}
    with pytest.raises(ArtifactError, match="variant contract"):
        validate_compare_config(root)

    # Разные наборы ID и разные denominator в парном сравнении.
    left = pl.DataFrame({
        "request_id": ["q1", "q2"],
        "recall_10": [1.0, 0.0], "recall_100": [1.0, 0.0],
        "mrr_10": [1.0, 0.0], "judged_10": [1.0, 1.0],
        "status_recall_10": ["scored", "scored"],
        "status_recall_100": ["scored", "scored"],
        "status_mrr_10": ["scored", "scored"],
        "status_judged_10": ["scored", "scored"],
    })
    right_diff_ids = left.with_columns(pl.lit("q3").alias("request_id"))
    with pytest.raises(ArtifactError, match="ID sets"):
        _compare_wide_personal(left, right_diff_ids, n_boot=1000, seed=42)
    right_diff_den = left.with_columns(
        pl.when(pl.col("request_id") == "q2").then(pl.lit("no_known_positives"))
        .otherwise(pl.col("status_recall_10")).alias("status_recall_10")
    ).with_columns(
        pl.when(pl.col("request_id") == "q2").then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("recall_10")).alias("recall_10")
    )
    with pytest.raises(ArtifactError, match="different denominator"):
        _compare_wide_personal(left, right_diff_den, n_boot=1000, seed=42)
    with pytest.raises(ArtifactError, match="different denominator"):
        _compare_wide_wands(left, right_diff_den, n_boot=1000, seed=42)

    # Одинаковый Recall@100 при разных ID фиксированного списка не пропускается.
    left_pred = pl.DataFrame({"request_id": ["q1"], "item_id": ["i1"], "rank": [1]})
    right_pred = pl.DataFrame({"request_id": ["q1"], "item_id": ["i2"], "rank": [1]})
    with pytest.raises(ArtifactError, match="fixed candidate list changed"):
        _check_fixed_candidates(
            {"reader": "wands_hybrid", "predictions": left_pred},
            {"reader": "wands_hybrid", "predictions": right_pred},
            InputCache(),
        )


def test_compare_does_not_import_heavy_models(tmp_path):
    import subprocess
    import sys

    hybrid_dir, rerank_dir = _build_wands_fixtures(tmp_path)
    chains = _wands_chain_cfg(tmp_path, hybrid_dir, rerank_dir)
    pairs = [
        {"name": "bm25_to_dense", "benchmark": "C", "left": "bm25",
         "right": "dense", "dates": ["train"], "protocol": "full_catalog",
         "fixed_candidates": False},
    ]
    cfg = _compare_cfg(tmp_path, chains, pairs, run_id="cmp_import")
    cfg_path = tmp_path / "compare_import.yaml"
    OmegaConf.save(cfg, cfg_path)
    script = tmp_path / "run_compare_subprocess.py"
    script.write_text(
        "import sys\n"
        "from main import main\n"
        f"main(['--config', r'{cfg_path}', '--stage', 'compare'])\n"
        "heavy = [m for m in ('torch','implicit','catboost','faiss','transformers',"
        "'sentence_transformers','bm25s') if m in sys.modules]\n"
        "assert not heavy, heavy\n",
        encoding="utf-8",
    )
    import os

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=root, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
