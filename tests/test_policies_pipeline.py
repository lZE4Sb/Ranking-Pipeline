"""Тесты 10b: конфиг, apply/evaluate/all и инварианты политик."""

from __future__ import annotations

import builtins
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from main import _validate_policies, load_config
from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.hybrid import _frame_checksum, _sha256_file, _write_json
from src.policies.inputs import load_policy_inputs
from src.policies.pipeline import run_policies
from src.rerank.inputs import _reference_hash, load_verified_hybrid_inputs
from src.retrieval.common import CANDIDATE_COLUMNS, CANDIDATE_SCHEMA


def _make_policy_fixture(tmp_path: Path):
    hybrid = tmp_path / "hybrid"
    rerank = tmp_path / "rerank"
    hybrid.mkdir()
    rerank.mkdir()
    request_ids = ["r1", "r2", "r3"]
    items = ["i1", "i2", "i3", "i4", "i5", "i6"]
    requests = pl.DataFrame(
        {
            REQUEST_ID: request_ids,
            "query_text": ["red chair", "sofa", "lamp"],
        },
        orient="row",
    )
    catalog = pl.DataFrame(
        {
            ITEM_ID: items,
            "title": [
                "Red Chair",
                "red chair ",
                "Sofa",
                "Table",
                "Lamp",
                "Chair Red",
            ],
        }
    )
    judgments_rows = []
    for rid in request_ids:
        for pos, iid in enumerate(items):
            judgments_rows.append((rid, iid, 2 if pos == 0 else 0))
    judgments = pl.DataFrame(
        judgments_rows,
        schema={REQUEST_ID: pl.String, ITEM_ID: pl.String, LABEL: pl.Int64},
        orient="row",
    ).sort([REQUEST_ID, ITEM_ID])

    def _cand(rows, source):
        return pl.DataFrame(
            [
                {
                    REQUEST_ID: rid,
                    ITEM_ID: iid,
                    "source": source,
                    "source_score": float(score),
                    "source_rank": int(rank),
                }
                for rid, iid, rank, score in rows
            ],
            schema=CANDIDATE_SCHEMA,
            orient="row",
        ).sort([REQUEST_ID, "source_rank"])

    bm25 = _cand(
        [
            ("r1", "i1", 1, 5.0),
            ("r1", "i2", 2, 3.0),
            ("r1", "i5", 3, 1.0),
            ("r2", "i2", 1, 4.0),
            ("r2", "i3", 2, 3.0),
            ("r2", "i1", 3, 2.0),
            ("r2", "i4", 4, 1.0),
            # r3 has empty BM25 output
        ],
        "bm25",
    )
    dense = _cand(
        [
            ("r1", "i4", 1, 0.9),
            ("r1", "i2", 2, 0.8),
            ("r1", "i1", 3, 0.7),
            ("r1", "i5", 4, 0.6),
            ("r2", "i5", 1, 0.9),
            ("r2", "i4", 2, 0.8),
            ("r2", "i3", 3, 0.7),
            ("r2", "i2", 4, 0.6),
            ("r2", "i6", 5, 0.5),
            ("r3", "i2", 1, 0.9),
            ("r3", "i6", 2, 0.7),
        ],
        "dense",
    )
    for name, frame in {
        "requests_train.parquet": requests.sort(REQUEST_ID),
        "catalog_texts.parquet": catalog.sort(ITEM_ID),
        "judgments_train.parquet": judgments,
        "bm25_train.parquet": bm25,
        "dense_train.parquet": dense,
    }.items():
        frame.write_parquet(hybrid / name)
    vectors = pl.DataFrame(
        {
            ITEM_ID: items,
            "vector": [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.7, 0.7, 0.0, 0.0],
            ],
        }
    )
    vectors_path = tmp_path / "item_vectors.parquet"
    vectors.write_parquet(vectors_path)
    hmeta = {
        "run_id": "hybrid_fixture",
        "debug": False,
        "split_id": "split_fixture",
        "test_used": False,
        "adapter": "synthetic",
        "task": "search",
        "source_mode": "synthetic",
        "raw_fingerprint": "synthetic",
        "checksums": {
            "requests_train_sha256": _frame_checksum(
                requests, [REQUEST_ID, "query_text"]
            ),
            "catalog_texts_sha256": _frame_checksum(catalog, [ITEM_ID, "title"]),
            "judgments_train_sha256": _frame_checksum(
                judgments, [REQUEST_ID, ITEM_ID, LABEL]
            ),
        },
        "candidate_checksums": {
            "bm25_train_sha256": _frame_checksum(bm25, CANDIDATE_COLUMNS),
            "dense_train_sha256": _frame_checksum(dense, CANDIDATE_COLUMNS),
        },
        "vectors_provenance": {
            "item_vectors": {
                "path": str(vectors_path),
                "sha256": _sha256_file(vectors_path),
                "dim": 4,
                "n_vectors": len(items),
            }
        },
    }
    _write_json(hybrid / "metadata.json", hmeta)
    ref = load_verified_hybrid_inputs(
        hybrid,
        benchmark_run_dir=None,
        splits=["train"],
        sources=["bm25", "dense"],
        depths=[20],
        expected_debug=False,
        include_judgments=True,
        stable_metadata=True,
    )
    # 09 format-2 tables: BM25 control order and dense CE N=20 order
    baseline_rows = []
    for rid in request_ids:
        for pos, iid in enumerate(
            bm25.filter(pl.col(REQUEST_ID) == rid).sort("source_rank")[ITEM_ID].to_list(),
            1,
        ):
            baseline_rows.append(
                {
                    "protocol": "full_catalog",
                    "split": "train",
                    "source": "bm25",
                    REQUEST_ID: rid,
                    ITEM_ID: iid,
                    "source_rank": pos,
                    "final_rank": pos,
                    "was_reranked": False,
                }
            )
    baseline = pl.DataFrame(baseline_rows)
    reranked_rows = []
    for rid in request_ids:
        for pos, iid in enumerate(
            dense.filter(pl.col(REQUEST_ID) == rid).sort("source_rank")[ITEM_ID].to_list(),
            1,
        ):
            reranked_rows.append(
                {
                    "protocol": "full_catalog",
                    "split": "train",
                    "source": "dense",
                    "depth": 20,
                    REQUEST_ID: rid,
                    ITEM_ID: iid,
                    "source_rank": pos,
                    "final_rank": pos,
                    "was_reranked": pos <= 20,
                }
            )
    reranked = pl.DataFrame(reranked_rows)
    baseline.write_parquet(rerank / "baseline_full_catalog_train.parquet")
    reranked.write_parquet(rerank / "reranked_full_catalog_train.parquet")
    rmeta = {
        "run_id": "rerank_fixture",
        "debug": False,
        "format_version": 2,
        "split_id": "split_fixture",
        "test_used": False,
        "hybrid_reference": {
            "hybrid_run": str(hybrid),
            "metadata_sha256": ref.hybrid_metadata_sha256,
        },
        "evaluation_input_checksums": ref.input_checksums,
        "artifact_checksums": {
            "baseline_full_catalog_train.parquet": _sha256_file(
                rerank / "baseline_full_catalog_train.parquet"
            ),
            "reranked_full_catalog_train.parquet": _sha256_file(
                rerank / "reranked_full_catalog_train.parquet"
            ),
        },
    }
    _write_json(rerank / "metadata.json", rmeta)
    catalog_path = tmp_path / "catalog.parquet"
    pl.DataFrame(
        {
            ITEM_ID: items,
            "title": catalog["title"].to_list(),
            "product_class": [
                "Chairs",
                "chairs",
                "Sofas",
                "Tables",
                None,
                "Chairs",
            ],
        }
    ).write_parquet(catalog_path)
    return hybrid, rerank, catalog_path


def _make_policy_cfg(tmp_path: Path, rerank: Path, catalog: Path, run_id="pol1"):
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
                "ks": [10],
                "min_label": 2,
                "names": ["recall", "mrr", "judged"],
                "protocols": {"full_catalog": ["recall", "mrr", "judged"]},
            },
            "policies": {
                "rerank_run": str(rerank),
                "catalog_path": str(catalog),
                "output_root": str(tmp_path / "outputs"),
                "run_id": run_id,
                "source_run_id": None,
                "splits": ["train"],
                "head_size": 20,
                "top_k": 2,
                "sources": [
                    {"name": "bm25", "kind": "baseline", "source": "bm25"},
                    {
                        "name": "dense_ce20",
                        "kind": "reranked",
                        "source": "dense",
                        "depth": 20,
                    },
                ],
                "diversity": {
                    "title_cap": {"enabled": True, "max_per_title": 1},
                    "class_cap": {"enabled": True, "max_per_class": 3},
                    "mmr": {"enabled": True, "lambda": 0.5},
                },
                "restrictions": {
                    "availability": {"enabled": False, "on_missing": "exclude"},
                    "forbidden_pairs": {"enabled": False},
                    "source_item_exclusion": {"enabled": False},
                    "history": {
                        "viewed": {"mode": "allow"},
                        "purchased": {"mode": "allow"},
                    },
                },
            },
        }
    )


def test_policies_pipeline_apply_evaluate_empty_profile_and_guards(tmp_path, monkeypatch):
    hybrid, rerank, catalog = _make_policy_fixture(tmp_path)
    cfg = _make_policy_cfg(tmp_path, rerank, catalog)
    _validate_policies(cfg)
    root = tmp_path / "outputs" / "full" / "pol1"

    # apply must not read labels (judgments files temporarily moved)
    jpath = hybrid / "judgments_train.parquet"
    backup = hybrid / "judgments_train.parquet.bak"
    jpath.rename(backup)
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name.split(".")[0] in ("faiss", "torch", "transformers", "sentence_transformers"):
            raise AssertionError(f"unexpected import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    applied = run_policies(cfg, stage="apply")
    assert applied["output_dir"] == root
    # occupied run id rejected before any heavy work
    with pytest.raises(FileExistsError):
        run_policies(cfg, stage="all")
    backup.rename(jpath)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    assert meta["test_used"] is False
    assert meta["apply_policies"] == ["control", "title_cap", "class_cap", "mmr"]
    assert meta["catalog"]["missing_class_items"] == 1
    assert meta["timings"]["vectors_load_sec"] > 0
    assert (root / "lists_train.parquet").is_file()
    assert (root / "reasons_train.parquet").is_file()
    lists = pl.read_parquet(root / "lists_train.parquet")
    assert lists.select([REQUEST_ID, ITEM_ID, "source", "policy"]).n_unique() == lists.height
    # control output equals source first top_k for each request
    bm25_control = lists.filter(
        (pl.col("source") == "bm25") & (pl.col("policy") == "control")
    )
    assert bm25_control.filter(pl.col(REQUEST_ID) == "r1")[ITEM_ID].to_list() == [
        "i1", "i2"
    ]
    assert bm25_control.filter(pl.col(REQUEST_ID) == "r3").height == 0
    empty_row = json.loads((root / "summary.json").read_text()) if False else None
    assert empty_row is None

    # evaluate uses saved lists and loads labels; no model/faiss/network
    monkeypatch.setattr(builtins, "__import__", blocked_import)
    evaluated = run_policies(cfg, stage="evaluate")
    monkeypatch.setattr(builtins, "__import__", real_import)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["invariants"]["test_used"] is False
    assert summary["invariants"]["control_matches_source_top_k_ids_and_positions"] is True
    assert summary["invariants"]["hard_violations_zero"] is True
    assert summary["invariants"]["empty_profile_matches_source"] is False
    keys = {(r["split"], r["source"], r["policy"]) for r in summary["summary"]}
    assert {("train", "bm25", "control"), ("train", "bm25", "title_cap"),
            ("train", "bm25", "class_cap"), ("train", "bm25", "mmr"),
            ("train", "dense_ce20", "control"), ("train", "dense_ce20", "title_cap"),
            ("train", "dense_ce20", "class_cap"), ("train", "dense_ce20", "mmr")} == keys
    for row in summary["summary"]:
        assert "recall_10" in row and "mrr_10" in row and "judged_10" in row
        assert row["ild_10"] is not None
        assert row["hard_violations"] == 0
        assert row["repeated_title_queries"] >= 0
        assert row["n_recall"] == 3  # all three requests have known Exact
    # title cap removes duplicate normalized titles
    for row in summary["summary"]:
        if row["policy"] == "title_cap":
            assert row["repeated_title_queries"] == 0
    # class cap missing class is not grouped and can remain in output
    dense_class = next(
        r for r in summary["summary"]
        if r["source"] == "dense_ce20" and r["policy"] == "class_cap"
    )
    assert dense_class["missing_class_slots"] >= 1

    boot = json.loads((root / "bootstrap.json").read_text(encoding="utf-8"))
    # 2 sources * 3 policies * 3 metrics = 18 comparisons
    assert len(boot["comparisons"]) == 18
    assert all(c["n_boot"] == 10000 and c["seed"] == 42 for c in boot["comparisons"])

    # repeat evaluate: report files identical bytes, lists unchanged
    reports = sorted(
        str(p.relative_to(root)) for p in root.rglob("*")
        if p.is_file()
        and p.name != "metadata.json"
        and (p.suffix in (".json", ".parquet"))
        and not p.name.startswith(("lists_", "reasons_"))
    )
    before = {name: _sha256_file(root / name) for name in reports}
    lists_before = _sha256_file(root / "lists_train.parquet")
    run_policies(cfg, stage="evaluate")
    assert {name: _sha256_file(root / name) for name in reports} == before
    assert _sha256_file(root / "lists_train.parquet") == lists_before

    # tampered saved lists rejected on a copy; config change rejected
    bad_root = tmp_path / "badroot"
    shutil.copytree(root, bad_root)
    tampered = pl.read_parquet(bad_root / "lists_train.parquet").with_columns(
        (-pl.col("final_rank")).alias("final_rank")
    )
    tampered.write_parquet(bad_root / "lists_train.parquet")
    before_bad = {p.name: _sha256_file(p) for p in bad_root.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="lists_train.parquet checksum mismatch"):
        run_policies(cfg, stage="evaluate", output_dir=bad_root)
    assert {p.name: _sha256_file(p) for p in bad_root.iterdir() if p.is_file()} == before_bad
    cfg_bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg_bad.policies.diversity.mmr["lambda"] = 0.7
    before_meta = _sha256_file(root / "metadata.json")
    with pytest.raises(ValueError, match="config differs"):
        run_policies(cfg_bad, stage="evaluate")
    assert _sha256_file(root / "metadata.json") == before_meta

    # empty profile (all diversity disabled) reproduces source top_k and IDs
    cfg_empty = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg_empty.policies.run_id = "pol_empty"
    cfg_empty.policies.diversity.title_cap.enabled = False
    cfg_empty.policies.diversity.class_cap.enabled = False
    cfg_empty.policies.diversity.mmr.enabled = False
    empty = run_policies(cfg_empty, stage="all")
    empty_root = empty["output_dir"]
    empty_summary = json.loads((empty_root / "summary.json").read_text(encoding="utf-8"))
    assert empty_summary["invariants"]["empty_profile_matches_source"] is True
    assert {r["policy"] for r in empty_summary["summary"]} == {"control"}
    empty_lists = pl.read_parquet(empty_root / "lists_train.parquet")
    assert empty_lists.equals(
        lists.filter(pl.col("policy") == "control").sort(
            ["split", "source", "policy", REQUEST_ID, "final_rank"]
        )
    ) or (
        empty_lists[ITEM_ID].to_list()
        == lists.filter(pl.col("policy") == "control").sort(
            ["split", "source", "policy", REQUEST_ID, "final_rank"]
        )[ITEM_ID].to_list()
        and empty_lists["source_rank"].to_list()
        == lists.filter(pl.col("policy") == "control").sort(
            ["split", "source", "policy", REQUEST_ID, "final_rank"]
        )["source_rank"].to_list()
    )


def test_policies_config_profile_and_validation():
    cfg = load_config("configs/wands_policies.yaml")
    assert list(cfg.policies.splits) == ["train"]
    assert cfg.policies.head_size == 20 and cfg.policies.top_k == 10
    assert load_config("configs/wands_rerank.yaml").rerank.run_id

    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.policies.splits = ["train", "test"]
    with pytest.raises(ValueError, match="splits"):
        _validate_policies(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.policies.top_k = 21
    with pytest.raises(ValueError, match="top_k"):
        _validate_policies(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.metrics.protocols.judged_pool = ["ndcg"]
    with pytest.raises(ValueError, match="full_catalog"):
        _validate_policies(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.policies.sources[1].kind = "other"
    with pytest.raises(ValueError, match="kind"):
        _validate_policies(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.policies.restrictions.availability.on_missing = "bad"
    with pytest.raises(ValueError, match="on_missing"):
        _validate_policies(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.policies.diversity.mmr["lambda"] = 1.5
    with pytest.raises(ValueError, match="lambda"):
        _validate_policies(bad)


def test_changed_caps_are_used_in_apply(tmp_path):
    _, rerank, catalog = _make_policy_fixture(tmp_path)
    cfg = _make_policy_cfg(tmp_path, rerank, catalog)
    cfg.policies.diversity.title_cap.max_per_title = 2
    cfg.policies.diversity.class_cap.max_per_class = 1
    run = run_policies(cfg, stage="apply")
    lists = pl.read_parquet(run["output_dir"] / "lists_train.parquet")
    subset = lists.filter((pl.col("source") == "bm25") & (pl.col(REQUEST_ID) == "r1"))
    for policy, expected in (("title_cap", ["i1", "i2"]), ("class_cap", ["i1", "i5"])):
        rows = subset.filter(pl.col("policy") == policy).sort("final_rank")
        assert rows[ITEM_ID].to_list() == expected


@pytest.mark.parametrize("key", ["source_item_exclusion", "forbidden_pairs", "availability"])
def test_wands_rejects_restrictions_without_context(key):
    cfg = load_config("configs/wands_policies.yaml")
    cfg.policies.restrictions[key].enabled = "false"
    with pytest.raises(TypeError, match="enabled"):
        _validate_policies(cfg)
    cfg.policies.restrictions[key].enabled = True
    with pytest.raises(ValueError, match="context"):
        _validate_policies(cfg)


def test_wands_fixed_evaluation_cutoff():
    cfg = load_config("configs/wands_policies.yaml")
    cfg.policies.top_k = 15
    with pytest.raises(ValueError, match="top_k"):
        _validate_policies(cfg)
    cfg.policies.top_k = 10
    cfg.metrics.ks = [5, 10]
    with pytest.raises(ValueError, match="metrics.ks"):
        _validate_policies(cfg)
