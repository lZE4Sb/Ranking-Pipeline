"""Тесты этапа 09: Cross-Encoder, кеш логитов, rerank и hybrid-этапы 09b."""

from __future__ import annotations

import builtins
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from main import _validate_rerank, load_config
from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.hybrid import _frame_checksum, _sha256_file, _write_json
from src.rerank.inputs import load_verified_hybrid_inputs
from src.rerank.model import CE_MAX_LENGTH, CE_MODEL, CE_REVISION
from src.rerank.pipeline import run_rerank
from src.rerank.rerank import (
    build_baseline,
    rerank_prefix,
    validate_reranked,
)
from src.retrieval.common import CANDIDATE_COLUMNS, CANDIDATE_SCHEMA
from src.retrieval.fusion import FUSED_COLUMNS, fuse_rrf, rrf_top


class FakeScorer:
    cache_identity = "test_fixture_v1"

    def __init__(self, fn=None):
        self.fn = fn or (lambda q, t: float(len(t)) + 0.01 * len(q))
        self.calls = 0
        self.batch_sizes = []
        self.device = "cpu"
        self.batch_size = 2
        self.torch = None
        self.environment = {
            "torch": "fake",
            "transformers": "fake",
            "cuda_available": False,
            "device_name": "cpu",
            "requested_device": "cpu",
        }
        self.tokenization = {
            "tokenizer_class": "FakeTokenizer",
            "max_length": CE_MAX_LENGTH,
            "truncation": True,
            "padding": "per_batch",
            "precision": "fp32",
            "input": "query_text,title",
            "prefix": None,
        }
        self.model_info = {
            "model": CE_MODEL,
            "revision": CE_REVISION,
            "model_class": "Fake",
            "num_labels": 1,
        }

    def score_pairs(self, pairs):
        self.calls += 1
        self.batch_sizes.append(len(pairs))
        arr = np.asarray([self.fn(q, t) for q, t in pairs], dtype=np.float32)
        return arr, {
            "n_pairs": len(pairs),
            "n_batches": 1,
            "tokenization_sec": 0.0,
            "inference_sec": 0.0,
        }

    def vram_peak_bytes(self):
        return None


class RaisingScorer:
    cache_identity = "test_fixture_v1"

    def __init__(self):
        self.calls = 0
        self.device = "cpu"
        self.batch_size = 2
        self.torch = None

    def score_pairs(self, pairs):
        self.calls += 1
        raise AssertionError("model/scorer must not be used on cache hit")


# --- cache -----------------------------------------------------------------


# --- rerank ordering -------------------------------------------------------


def test_rerank_prefix_ties_tail_short_empty_and_errors():
    source = pl.DataFrame(
        {
            REQUEST_ID: ["q1"] * 5,
            ITEM_ID: ["a", "b", "c", "d", "e"],
            "source_rank": [1, 2, 3, 4, 5],
            "source_score": [5.0, 4.0, 3.0, 2.0, 1.0],
        }
    )
    lookup = {
        ("q1", "a"): 1.0,
        ("q1", "b"): 2.0,
        ("q1", "c"): 2.0,
        ("q1", "d"): 0.5,
        ("q1", "e"): 3.0,
    }
    out = rerank_prefix(
        source,
        protocol="full_catalog",
        split="train",
        source="bm25",
        depth=3,
        score_lookup=lookup,
    )
    assert out[ITEM_ID].to_list() == ["b", "c", "a", "d", "e"]
    assert out["final_rank"].to_list() == [1, 2, 3, 4, 5]
    assert out["source_rank"].to_list() == [2, 3, 1, 4, 5]
    assert out["was_reranked"].to_list() == [True, True, True, False, False]
    assert out["ce_logit"].to_list() == [2.0, 2.0, 1.0, 0.5, 3.0]
    validate_reranked(source, out, depth=3)

    # N >= length: rerank whole list; missing head logit raises
    whole = rerank_prefix(
        source,
        protocol="full_catalog",
        split="train",
        source="bm25",
        depth=10,
        score_lookup=lookup,
    )
    assert whole[ITEM_ID].to_list() == ["e", "b", "c", "a", "d"]
    assert whole["was_reranked"].all()
    with pytest.raises(ValueError, match="missing CE logit"):
        rerank_prefix(
            source,
            protocol="full_catalog",
            split="train",
            source="bm25",
            depth=5,
            score_lookup={("q1", "a"): 1.0},
        )
    # short list and empty list
    one = source.head(1)
    short = rerank_prefix(
        one,
        protocol="full_catalog",
        split="train",
        source="bm25",
        depth=10,
        score_lookup={("q1", "a"): 1.0},
    )
    assert short["final_rank"].to_list() == [1]
    empty = rerank_prefix(
        source.head(0),
        protocol="full_catalog",
        split="train",
        source="bm25",
        depth=3,
        score_lookup={},
    )
    assert empty.height == 0
    # baseline
    base = build_baseline(
        source,
        protocol="full_catalog",
        split="train",
        source="bm25",
        score_lookup=lookup,
    )
    assert base[ITEM_ID].to_list() == ["a", "b", "c", "d", "e"]
    assert base["final_rank"].to_list() == [1, 2, 3, 4, 5]
    assert base["was_reranked"].sum() == 0


def test_rerank_detects_membership_and_tail_changes():
    source = pl.DataFrame(
        {
            REQUEST_ID: ["q"] * 3,
            ITEM_ID: ["a", "b", "c"],
            "source_rank": [1, 2, 3],
            "source_score": [3.0, 2.0, 1.0],
        }
    )
    lookup = {("q", "a"): 1.0, ("q", "b"): 3.0, ("q", "c"): 2.0}
    out = rerank_prefix(
        source,
        protocol="full_catalog",
        split="train",
        source="bm25",
        depth=1,
        score_lookup=lookup,
    )
    assert out[ITEM_ID].to_list() == ["a", "b", "c"]
    bad_tail = out.with_columns(
        pl.when(pl.col(ITEM_ID) == "c").then(pl.lit("x")).otherwise(pl.col(ITEM_ID)).alias(ITEM_ID)
    )
    with pytest.raises(ValueError, match="membership"):
        validate_reranked(source, bad_tail, depth=1)


# --- synthetic 08 run and benchmark judged_pool ----------------------------


def _make_synthetic_08(tmp_path: Path):
    hybrid = tmp_path / "hybrid"
    benchmark = tmp_path / "benchmark"
    hybrid.mkdir()
    benchmark.mkdir()
    (benchmark / "predictions" / "bm25").mkdir(parents=True)
    (benchmark / "validation").mkdir()
    train_ids = ["r1", "r2"]
    val_ids = ["v1"]
    requests_train = pl.DataFrame(
        {REQUEST_ID: train_ids, "query_text": ["alpha", "beta"]}, orient="row"
    )
    requests_val = pl.DataFrame(
        {REQUEST_ID: val_ids, "query_text": ["gamma"]}, orient="row"
    )
    catalog = pl.DataFrame(
        {
            ITEM_ID: ["i1", "i2", "i3", "i4", "i5"],
            "title": [
                "alpha item",
                "beta item",
                "gamma item",
                "delta item",
                "epsilon item",
            ],
        }
    )
    items = catalog[ITEM_ID].to_list()

    def _judgments(rows):
        return pl.DataFrame(
            rows,
            schema={REQUEST_ID: pl.String, ITEM_ID: pl.String, LABEL: pl.Int64},
            orient="row",
        )

    j_train = _judgments(
        [("r1", "i1", 2), ("r1", "i2", 1), ("r1", "i3", 0), ("r1", "i4", 0), ("r1", "i5", 0)]
        + [("r2", "i1", 0), ("r2", "i2", 2), ("r2", "i3", 1), ("r2", "i4", 0), ("r2", "i5", 0)]
    )
    j_val = _judgments(
        [("v1", "i1", 2), ("v1", "i2", 0), ("v1", "i3", 1), ("v1", "i4", 0), ("v1", "i5", 0)]
    )

    def _cand(q, iid, rank, score, source):
        return (q, iid, source, float(score), int(rank))

    bm25_train = pl.DataFrame(
        [_cand("r1", "i1", 1, 5.0, "bm25"), _cand("r1", "i2", 2, 3.0, "bm25"),
         _cand("r1", "i4", 3, 1.0, "bm25"), _cand("r2", "i2", 1, 4.0, "bm25"),
         _cand("r2", "i3", 2, 2.0, "bm25")],
        schema=CANDIDATE_SCHEMA, orient="row",
    ).sort([REQUEST_ID, "source_rank"])
    dense_train = pl.DataFrame(
        [
            _cand("r1", iid, pos, 1.0 - 0.2 * pos, "dense")
            for pos, iid in enumerate(items, 1)
        ]
        + [
            _cand("r2", iid, pos, 0.8 - 0.2 * pos, "dense")
            for pos, iid in enumerate(items, 1)
        ],
        schema=CANDIDATE_SCHEMA, orient="row",
    ).sort([REQUEST_ID, "source_rank"])
    bm25_val = pl.DataFrame(
        [_cand("v1", "i1", 1, 4.0, "bm25"), _cand("v1", "i2", 2, 2.0, "bm25")],
        schema=CANDIDATE_SCHEMA, orient="row",
    ).sort([REQUEST_ID, "source_rank"])
    dense_val = pl.DataFrame(
        [_cand("v1", iid, pos, 0.9 - 0.2 * pos, "dense") for pos, iid in enumerate(items[:4], 1)],
        schema=CANDIDATE_SCHEMA, orient="row",
    ).sort([REQUEST_ID, "source_rank"])
    rrf_train = rrf_top(
        fuse_rrf(bm25_train, dense_train, limit=100, constant=60.0, source_limit=100),
        limit=100,
    )
    rrf_val = rrf_top(
        fuse_rrf(bm25_val, dense_val, limit=100, constant=60.0, source_limit=100),
        limit=100,
    )
    for name, frame in {
        "requests_train.parquet": requests_train.sort(REQUEST_ID),
        "requests_validation.parquet": requests_val.sort(REQUEST_ID),
        "catalog_texts.parquet": catalog.sort(ITEM_ID),
        "judgments_train.parquet": j_train.sort([REQUEST_ID, ITEM_ID]),
        "judgments_validation.parquet": j_val.sort([REQUEST_ID, ITEM_ID]),
        "bm25_train.parquet": bm25_train,
        "dense_train.parquet": dense_train,
        "bm25_validation.parquet": bm25_val,
        "dense_validation.parquet": dense_val,
        "rrf_train.parquet": rrf_train,
        "rrf_validation.parquet": rrf_val,
    }.items():
        frame.write_parquet(hybrid / name)
    meta = {
        "run_id": "hybrid_test",
        "debug": False,
        "split_id": "split123",
        "test_used": False,
        "adapter": "synthetic",
        "task": "search",
        "checksums": {
            "requests_train_sha256": _frame_checksum(
                requests_train, [REQUEST_ID, "query_text"]
            ),
            "requests_validation_sha256": _frame_checksum(
                requests_val, [REQUEST_ID, "query_text"]
            ),
            "catalog_texts_sha256": _frame_checksum(catalog, [ITEM_ID, "title"]),
            "judgments_train_sha256": _frame_checksum(
                j_train, [REQUEST_ID, ITEM_ID, LABEL]
            ),
            "judgments_validation_sha256": _frame_checksum(
                j_val, [REQUEST_ID, ITEM_ID, LABEL]
            ),
        },
        "candidate_checksums": {
            "bm25_train_sha256": _frame_checksum(bm25_train, CANDIDATE_COLUMNS),
            "dense_train_sha256": _frame_checksum(dense_train, CANDIDATE_COLUMNS),
            "bm25_validation_sha256": _frame_checksum(bm25_val, CANDIDATE_COLUMNS),
            "dense_validation_sha256": _frame_checksum(dense_val, CANDIDATE_COLUMNS),
        },
        "fusion_checksums": {
            "rrf_train_sha256": _frame_checksum(rrf_train, FUSED_COLUMNS),
            "rrf_validation_sha256": _frame_checksum(rrf_val, FUSED_COLUMNS),
        },
    }
    _write_json(hybrid / "metadata.json", meta)

    # benchmark 07b judged_pool orders
    bench_requests = requests_train.sort(REQUEST_ID).select([REQUEST_ID, "query_text"])
    bench_requests.write_parquet(benchmark / "requests.parquet")
    benchmark_train_pred = pl.DataFrame(
        [
            ("r1", "i1", 5.0), ("r1", "i2", 1.0), ("r1", "i3", 0.5),
            ("r1", "i4", 0.2), ("r1", "i5", 0.0),
            ("r2", "i2", 4.0), ("r2", "i3", 0.5), ("r2", "i1", 0.1),
            ("r2", "i4", 0.05), ("r2", "i5", 0.02),
        ],
        schema={REQUEST_ID: pl.String, ITEM_ID: pl.String, "score": pl.Float64},
        orient="row",
    )
    benchmark_train_pred.write_parquet(
        benchmark / "predictions" / "bm25" / "judged_pool.parquet"
    )
    j_train.sort([REQUEST_ID, ITEM_ID]).write_parquet(benchmark / "judgments.parquet")
    val_requests = requests_val.sort(REQUEST_ID).select([REQUEST_ID, "query_text"])
    val_judgments = j_val.sort([REQUEST_ID, ITEM_ID])
    val_requests.write_parquet(benchmark / "validation" / "requests.parquet")
    val_judgments.write_parquet(benchmark / "validation" / "judgments.parquet")
    val_pred = pl.DataFrame(
        [
            ("v1", "i1", 5.0, "bm25"), ("v1", "i3", 0.5, "bm25"),
            ("v1", "i2", 0.0, "bm25"), ("v1", "i4", -0.1, "bm25"),
            ("v1", "i5", -0.2, "bm25"), ("v1", "i1", 99.0, "other"),
        ],
        schema={
            REQUEST_ID: pl.String,
            ITEM_ID: pl.String,
            "score": pl.Float64,
            "method": pl.String,
        },
        orient="row",
    )
    val_pred.write_parquet(
        benchmark / "validation" / "predictions_judged_pool.parquet"
    )
    val_meta = {
        "slice": "validation",
        "previously_used": True,
        "test_used": False,
        "methods": ["bm25"],
        "n_requests": 1,
    }
    _write_json(benchmark / "validation" / "metadata.json", val_meta)
    bmeta = {
        "debug": False,
        "split_id": "split123",
        "test_used": False,
        "checksums": {
            "requests_sha256": _frame_checksum(
                bench_requests, [REQUEST_ID, "query_text"]
            ),
            "judgments_sha256": _frame_checksum(
                j_train, [REQUEST_ID, ITEM_ID, LABEL]
            ),
        },
        "prediction_checksums": {
            "bm25/judged_pool": _frame_checksum(
                benchmark_train_pred, [REQUEST_ID, ITEM_ID, "score"]
            )
        },
        "validation": val_meta,
        "validation_checksums": {
            name: _sha256_file(benchmark / "validation" / name)
            for name in (
                "metadata.json",
                "requests.parquet",
                "judgments.parquet",
                "predictions_judged_pool.parquet",
            )
        },
    }
    _write_json(benchmark / "metadata.json", bmeta)
    return hybrid, benchmark


def _make_rerank_cfg(tmp_path: Path, hybrid: Path, benchmark: Path, run_id: str = "ce_run1"):
    return OmegaConf.create(
        {
            "general": {"seed": 42, "debug": False},
            "data": {
                "adapter": "synthetic",
                "task": "search",
                "labels": {"Irrelevant": 0, "Partial": 1, "Exact": 2},
                "split": {
                    "train_fraction": 0.6,
                    "validation_fraction": 0.2,
                    "test_fraction": 0.2,
                    "debug_fraction": 0.1,
                },
            },
            "retrieval": {
                "name": "bm25",
                "method": "lucene",
                "k1": 1.5,
                "b": 0.75,
                "k": 100,
            },
            "metrics": {
                "ks": [10, 100],
                "min_label": 2,
                "names": ["recall", "mrr", "judged", "ndcg"],
                "protocols": {
                    "full_catalog": ["recall", "mrr", "judged"],
                    "judged_pool": ["ndcg"],
                },
            },
            "rerank": {
                "hybrid_run": str(hybrid),
                "judged_pool_benchmark_run": str(benchmark),
                "output_root": str(tmp_path / "outputs"),
                "run_id": run_id,
                "source_run_id": None,
                "splits": ["train", "validation"],
                "sources": ["bm25", "dense", "rrf"],
                "depths": [10, 20, 50],
                "model": CE_MODEL,
                "revision": CE_REVISION,
                "device": "cpu",
                "max_length": CE_MAX_LENGTH,
                "batch_size": 2,
                "precision": "fp32",
                "cache_dir": str(tmp_path / "ce_cache"),
                "model_cache_dir": str(tmp_path / "model_cache"),
                "local_model": None,
            },
        }
    )


def test_verified_inputs_checksums_and_judged_pool_keys(tmp_path):
    hybrid, benchmark = _make_synthetic_08(tmp_path)
    ref = load_verified_hybrid_inputs(
        hybrid,
        benchmark_run_dir=benchmark,
        splits=["train", "validation"],
        sources=["bm25", "dense", "rrf"],
        depths=[10, 20, 50],
        expected_debug=False,
        include_judgments=True,
    )
    assert ref.judged_pool_enabled
    assert set(ref.lists) == {
        ("train", "bm25"),
        ("train", "dense"),
        ("train", "rrf"),
        ("validation", "bm25"),
        ("validation", "dense"),
        ("validation", "rrf"),
    }
    assert set(ref.judgments) == {"train", "validation"}
    assert len(ref.input_checksums) >= 8

    # tampered hybrid catalog checksum is rejected
    catalog_path = hybrid / "catalog_texts.parquet"
    original = catalog_path.read_bytes()
    catalog = pl.read_parquet(catalog_path).with_columns(
        pl.when(pl.col(ITEM_ID) == "i1")
        .then(pl.lit("changed"))
        .otherwise(pl.col("title"))
        .alias("title")
    )
    catalog.write_parquet(catalog_path)
    with pytest.raises(ValueError, match="catalog_texts.parquet checksum mismatch"):
        load_verified_hybrid_inputs(
            hybrid,
            benchmark_run_dir=benchmark,
            splits=["train"],
            sources=["bm25"],
            depths=[10],
            expected_debug=False,
        )
    catalog_path.write_bytes(original)

    # benchmark judged_pool keys must match judgments even if checksum is updated
    pred_path = benchmark / "predictions" / "bm25" / "judged_pool.parquet"
    pred = pl.read_parquet(pred_path).filter(
        ~((pl.col(REQUEST_ID) == "r1") & (pl.col(ITEM_ID) == "i5"))
    )
    pred.write_parquet(pred_path)
    bmeta_path = benchmark / "metadata.json"
    bmeta = json.loads(bmeta_path.read_text(encoding="utf-8"))
    bmeta["prediction_checksums"]["bm25/judged_pool"] = _frame_checksum(
        pred, [REQUEST_ID, ITEM_ID, "score"]
    )
    _write_json(bmeta_path, bmeta)
    with pytest.raises(ValueError, match="keys differ from judgments"):
        load_verified_hybrid_inputs(
            hybrid,
            benchmark_run_dir=benchmark,
            splits=["train"],
            sources=["bm25"],
            depths=[10],
            expected_debug=False,
            include_judgments=True,
        )


def test_pipeline_stages_invariants_replay_and_no_model_on_cache(tmp_path, monkeypatch):
    hybrid, benchmark = _make_synthetic_08(tmp_path)
    cfg = _make_rerank_cfg(tmp_path, hybrid, benchmark)
    _validate_rerank(cfg)
    root = tmp_path / "outputs" / "full" / "ce_run1"

    # score stage with fake deterministic scorer
    fake = FakeScorer()
    score_info = run_rerank(cfg, stage="score", scorer=fake)
    meta = score_info["metadata"]
    assert score_info["output_dir"] == root
    assert meta["hybrid_reference"]["split_id"] == "split123"
    assert meta["judged_pool_enabled"] is True
    assert meta["test_used"] is False
    assert meta["model"]["vram_peak_bytes"] is None
    assert meta["score"]["cache"]["cache_hit"] is False
    assert meta["score"]["latency"]["status"] == "measured"
    assert set(meta["score"]["latency"]["by_depth"]) == {"10", "20", "50"}
    assert meta["score"]["unique_text_pairs_full_catalog"] > 0
    scores = pl.read_parquet(root / "scores.parquet")
    assert "label" not in scores.columns
    assert scores["ce_logit"].is_finite().all()
    assert scores.select(["split", REQUEST_ID, ITEM_ID]).n_unique() == scores.height

    # occupied run_id rejected before model/scorer is touched
    blocking = RaisingScorer()
    with pytest.raises(FileExistsError):
        run_rerank(cfg, stage="all", scorer=blocking)
    assert blocking.calls == 0

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name.split(".")[0] in ("faiss", "torch", "transformers", "sentence_transformers"):
            raise AssertionError(f"unexpected import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    rerank_info = run_rerank(cfg, stage="rerank")
    meta = rerank_info["metadata"]
    assert (root / "baseline_full_catalog_train.parquet").is_file()
    assert (root / "reranked_full_catalog_validation.parquet").is_file()
    assert (root / "baseline_judged_pool_train.parquet").is_file()
    assert (root / "reranked_judged_pool_validation.parquet").is_file()
    assert "reranked_checksums" in meta
    reranked = pl.read_parquet(root / "reranked_full_catalog_train.parquet")
    for rid, group in reranked.filter(
        (pl.col("source") == "rrf") & (pl.col("depth") == 50)
    ).group_by(REQUEST_ID):
        assert group["final_rank"].sort().to_list() == list(
            range(1, group.height + 1)
        )
        assert group.select([ITEM_ID]).n_unique() == group.height
        assert "was_reranked" in group.columns
        assert group["ce_logit"].null_count() == 0

    # warm cache run: new run_id must read cache without loading model/scorer
    cfg_warm = _make_rerank_cfg(tmp_path, hybrid, benchmark, run_id="ce_run2")
    warm = run_rerank(cfg_warm, stage="all", scorer=RaisingScorer())
    warm_meta = warm["metadata"]
    assert warm_meta["score"]["cache"]["cache_hit"] is True
    assert warm_meta["score"]["cache"]["timings"]["model_loaded"] is False
    assert warm_meta["model"]["environment"]["torch"] == "fake"
    assert warm_meta["score"]["latency"]["status"] == "not_measured"

    # delete cache: evaluate must work from saved scores/tables without model/network
    shutil.rmtree(tmp_path / "ce_cache")
    monkeypatch.setattr(builtins, "__import__", blocked_import)
    eval_info = run_rerank(cfg, stage="evaluate")
    meta = eval_info["metadata"]
    monkeypatch.setattr(builtins, "__import__", real_import)
    full_summary = json.loads(
        (root / "full_catalog_summary.json").read_text(encoding="utf-8")
    )
    jp_summary = json.loads(
        (root / "judged_pool_summary.json").read_text(encoding="utf-8")
    )
    assert full_summary["metadata"]["test_used"] is False
    assert full_summary["metadata"]["validation_previously_used"] is True
    assert {r["split"] for r in full_summary["records"]} == {"train", "validation"}
    assert {r["method"] for r in full_summary["records"] if r["split"] == "train"} == {
        "bm25", "bm25:N=10", "bm25:N=20", "bm25:N=50",
        "dense", "dense:N=10", "dense:N=20", "dense:N=50",
        "rrf", "rrf:N=10", "rrf:N=20", "rrf:N=50",
    }
    assert set(jp_summary["records"][0]) >= {"value", "n_scored", "n_total", "exclusions"}
    assert {r["method"] for r in jp_summary["records"]} == {
        "bm25", "bm25:N=10", "bm25:N=20", "bm25:N=50"
    }
    assert "ceilings" in full_summary
    assert set(full_summary["ceilings"]["train"]["rrf"]) == {"10", "20", "50"}
    floor_recall = [
        r for r in full_summary["records"]
        if r["split"] == "train" and r["method"] == "rrf"
        and r["metric"] == "recall" and r["k"] == 10
    ]
    assert len(floor_recall) == 1
    boot = json.loads(
        (root / "full_catalog_bootstrap.json").read_text(encoding="utf-8")
    )
    assert len(boot["comparisons"]) == 108
    assert len(boot["cross_comparisons"]) == 24
    assert all(c["n_boot"] == 10000 and c["seed"] == 42 for c in boot["comparisons"])
    jp_boot = json.loads(
        (root / "judged_pool_bootstrap.json").read_text(encoding="utf-8")
    )
    assert len(jp_boot["comparisons"]) == 6

    # repeat evaluate: reports identical bytes, reranked/scores untouched
    reports = [
        "full_catalog_summary.json",
        "full_catalog_bootstrap.json",
        "full_catalog_table.parquet",
        "full_catalog_per_request.parquet",
        "judged_pool_summary.json",
        "judged_pool_bootstrap.json",
        "judged_pool_table.parquet",
        "judged_pool_per_request.parquet",
    ]
    templates = [
        "scores.parquet",
        "baseline_full_catalog_train.parquet",
        "reranked_full_catalog_train.parquet",
        "baseline_judged_pool_train.parquet",
        "reranked_judged_pool_train.parquet",
    ]
    before = {name: _sha256_file(root / name) for name in reports + templates}
    run_rerank(cfg, stage="evaluate")
    assert {name: _sha256_file(root / name) for name in reports + templates} == before

    # warm run produced same metric values as cold run
    for name in ("full_catalog_summary.json", "judged_pool_summary.json"):
        a = json.loads((root / name).read_text(encoding="utf-8"))["records"]
        b = json.loads((tmp_path / "outputs" / "full" / "ce_run2" / name).read_text(encoding="utf-8"))["records"]
        assert [r["value"] for r in a] == [r["value"] for r in b]

    # config changed for same run_id rejected before publishing
    cfg_bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg_bad.rerank.depths = [10, 20]
    before_meta = _sha256_file(root / "metadata.json")
    with pytest.raises(ValueError, match="config differs"):
        run_rerank(cfg_bad, stage="evaluate")
    assert _sha256_file(root / "metadata.json") == before_meta

    # tampered scores table on a copy rejected before publication
    bad_root = tmp_path / "badroot"
    shutil.copytree(root, bad_root)
    bad_scores = root / "scores.parquet"
    tampered = pl.read_parquet(bad_scores).with_columns(-pl.col("ce_logit"))
    tampered.write_parquet(bad_root / "scores.parquet")
    bad_before = {p.name: _sha256_file(p) for p in bad_root.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="scores.parquet checksum mismatch"):
        run_rerank(cfg, stage="rerank", output_dir=bad_root)
    assert {p.name: _sha256_file(p) for p in bad_root.iterdir() if p.is_file()} == bad_before

    # changed hybrid inputs rejected on replay with same run_id
    catalog_path = hybrid / "catalog_texts.parquet"
    catalog = pl.read_parquet(catalog_path).with_columns(
        pl.when(pl.col(ITEM_ID) == "i1")
        .then(pl.lit("changed"))
        .otherwise(pl.col("title"))
        .alias("title")
    )
    catalog.write_parquet(catalog_path)
    before_meta = _sha256_file(root / "metadata.json")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run_rerank(cfg, stage="evaluate")
    assert _sha256_file(root / "metadata.json") == before_meta


def test_rerank_config_profile_and_validation():
    cfg = load_config("configs/wands_rerank.yaml")
    assert cfg.rerank.sources == ["bm25", "dense", "rrf"] or list(cfg.rerank.sources) == ["bm25", "dense", "rrf"]
    assert list(cfg.rerank.depths) == [10, 20, 50]
    assert cfg.rerank.max_length == 128
    assert load_config("configs/wands_hybrid.yaml").hybrid.run_id
    assert load_config("configs/wands_benchmark.yaml").benchmark.run_id

    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.rerank.max_length = 64
    with pytest.raises(ValueError, match="max_length"):
        _validate_rerank(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.rerank.splits = ["train", "test"]
    with pytest.raises(ValueError, match="splits"):
        _validate_rerank(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.metrics.protocols.judged_pool = ["ndcg", "recall"]
    with pytest.raises(ValueError, match="judged_pool"):
        _validate_rerank(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.rerank.model = "other"
    with pytest.raises(ValueError, match="model"):
        _validate_rerank(bad)


def test_rerank_metadata_timing_changes_and_scoped_logits(tmp_path):
    hybrid, benchmark = _make_synthetic_08(tmp_path)
    cfg = _make_rerank_cfg(tmp_path, hybrid, benchmark)
    cfg.rerank.depths = [1, 2]
    info = run_rerank(cfg, stage="score", scorer=FakeScorer())
    root = info["output_dir"]
    for parent in (hybrid, benchmark):
        path = parent / "metadata.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["timings"] = {"evaluate_sec": 12.5}
        _write_json(path, data)
    run_rerank(cfg, stage="rerank")
    for protocol in ("full_catalog", "judged_pool"):
        rows = pl.read_parquet(root / f"reranked_{protocol}_train.parquet")
        assert rows["ce_logit"].is_not_null().to_list() == rows["was_reranked"].to_list()
        base = pl.read_parquet(root / f"baseline_{protocol}_train.parquet")
        assert base["ce_logit"].null_count() == base.height
    path = hybrid / "metadata.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["run_id"] = "changed"
    _write_json(path, data)
    with pytest.raises(ValueError, match="metadata changed"):
        run_rerank(cfg, stage="rerank")


def test_labels_needed_only_for_evaluate(tmp_path):
    hybrid, benchmark = _make_synthetic_08(tmp_path)
    cfg = _make_rerank_cfg(tmp_path, hybrid, benchmark)
    (benchmark / "validation" / "judgments.parquet").unlink()
    run_rerank(cfg, stage="score", scorer=FakeScorer())
    run_rerank(cfg, stage="rerank")
    with pytest.raises(FileNotFoundError, match="judgments"):
        run_rerank(cfg, stage="evaluate")
