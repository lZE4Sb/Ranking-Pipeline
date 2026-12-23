"""Тесты этапа 08b: RRF и стадии hybrid (без загрузки модели)."""

from __future__ import annotations

import builtins
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from main import _validate_hybrid, load_config
from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.data.splits import splits_checksum
from src.hybrid import run_hybrid
from src.retrieval.common import CANDIDATE_SCHEMA
from src.retrieval.embeddings import BGE_MODEL, BGE_QUERY_PREFIX, BGE_REVISION
from src.retrieval.fusion import (
    FUSED_COLUMNS,
    fuse_rrf,
    rrf_top,
    truncate_candidates,
)


def _candidate_frame(rows, source):
    return pl.DataFrame(
        [
            {
                REQUEST_ID: q,
                ITEM_ID: i,
                "source": source,
                "source_score": float(s),
                "source_rank": int(r),
            }
            for q, i, r, s in rows
        ],
        schema=CANDIDATE_SCHEMA,
    ).sort([REQUEST_ID, "source_rank"])


def _write_vectors(path, id_column, ids, vectors):
    frame = pl.DataFrame(
        {
            id_column: list(ids),
            "vector": [list(map(float, row)) for row in vectors],
        }
    )
    frame.write_parquet(path)
    return path


# --- RRF fusion ------------------------------------------------------------


def test_rrf_union_ranks_scores_ties_and_empty_sources():
    bm25 = _candidate_frame(
        [("q", "a", 1, 5.0), ("q", "b", 2, 3.0), ("q", "c", 3, 1.0)], "bm25"
    )
    dense = _candidate_frame(
        [("q", "b", 1, 0.9), ("q", "c", 2, 0.5), ("q", "d", 3, -0.1)], "dense"
    )
    fused = fuse_rrf(bm25, dense, limit=100, constant=60.0, source_limit=100)
    assert fused.columns == FUSED_COLUMNS
    rows = {r[ITEM_ID]: r for r in fused.iter_rows(named=True)}
    assert set(rows) == {"a", "b", "c", "d"}
    assert rows["a"]["bm25_rank"] == 1 and rows["a"]["dense_rank"] is None
    assert rows["a"]["has_bm25"] is True and rows["a"]["has_dense"] is False
    assert rows["a"]["source_score"] == pytest.approx(1 / 61)
    assert rows["b"]["source_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert rows["c"]["source_score"] == pytest.approx(1 / 63 + 1 / 62)
    assert rows["d"]["source_score"] == pytest.approx(1 / 63)
    assert fused[ITEM_ID].to_list()[0] == "b"
    assert fused["source"].unique().to_list() == ["rrf"]
    assert fused.select([REQUEST_ID, ITEM_ID]).n_unique() == fused.height
    assert fused["in_top_100"].all()
    assert rrf_top(fused, limit=2)[ITEM_ID].to_list() == ["b", "c"]
    assert fused["in_top_100"].sum() == 4

    # equal totals order by ascending item_id
    bm = _candidate_frame([("q", "a", 1, 2.0), ("q", "b", 2, 1.0)], "bm25")
    dn = _candidate_frame([("q", "a", 2, 1.0), ("q", "b", 1, 2.0)], "dense")
    tied = fuse_rrf(bm, dn, limit=100, source_limit=100)
    assert tied[ITEM_ID].to_list() == ["a", "b"]
    assert tied["source_score"].to_list()[0] == pytest.approx(
        tied["source_score"].to_list()[1]
    )

    # one empty source
    dense_empty = pl.DataFrame(schema=CANDIDATE_SCHEMA)
    one = fuse_rrf(bm25, dense_empty, limit=100, source_limit=100)
    assert one[ITEM_ID].to_list() == ["a", "b", "c"]
    assert one["dense_rank"].null_count() == one.height
    assert one["has_dense"].sum() == 0
    assert one["source_score"].to_list()[0] == pytest.approx(1 / 61)
    # both empty
    both = fuse_rrf(dense_empty, dense_empty, limit=100, source_limit=100)
    assert both.height == 0 and both.columns == FUSED_COLUMNS

    # 50+50 truncation removes ranks > 50
    long_rows = [("q", f"i{n:02d}", n, 100.0 - n) for n in range(1, 61)]
    long_frame = _candidate_frame(long_rows, "bm25")
    truncated = truncate_candidates(long_frame, 50)
    assert truncated.height == 50 and truncated["source_rank"].max() == 50
    with pytest.raises(ValueError, match="positive"):
        truncate_candidates(long_frame, 0)


def test_rrf_rejects_invalid_sources():
    good = _candidate_frame([("q", "a", 1, 1.0)], "bm25")
    bad_bm25 = _candidate_frame(
        [("q", "a", 1, 1.0), ("q", "b", 2, 2.0)], "bm25"
    )
    with pytest.raises(ValueError, match="ordered by decreasing"):
        fuse_rrf(bad_bm25, _candidate_frame([], "dense"), limit=100, source_limit=100)
    bad_dense = _candidate_frame([("q", "a", 2, 1.0)], "dense")
    with pytest.raises(ValueError, match="contiguous"):
        fuse_rrf(good, bad_dense, limit=100, source_limit=100)


# --- hybrid pipeline (import mode, synthetic tiny dataset) -----------------


def _make_cfg(tmp_path: Path, run_id: str = "run1"):
    cfg = OmegaConf.create(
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
                "names": ["recall", "mrr", "judged"],
                "protocols": {"full_catalog": ["recall", "mrr", "judged"]},
            },
            "dense": {
                "mode": "import",
                "model": BGE_MODEL,
                "revision": BGE_REVISION,
                "dim": 2,
                "query_prefix": BGE_QUERY_PREFIX,
                "batch_size": 2,
                "max_length": 8,
                "precision": "fp32",
                "device": "cpu",
                "cache_dir": str(tmp_path / "cache"),
                "model_cache_dir": str(tmp_path / "model_cache"),
                "query_vectors_path": str(tmp_path / "queries.parquet"),
                "item_vectors_path": str(tmp_path / "items.parquet"),
            },
            "hybrid": {
                "output_root": str(tmp_path / "outputs"),
                "run_id": run_id,
                "input_rank_limit": 100,
                "rrf_constant": 60.0,
                "rrf_top_k": 100,
                "diagnostic_rank_limit": 50,
                "benchmark_dir": None,
                "source_run_id": None,
            },
        }
    )
    return cfg


def _make_prepared(tmp_path: Path):
    train_ids = ["r1", "r2", "r3", "r4"]
    val_ids = ["v1", "v2"]
    test_ids = ["t1", "t2"]
    all_ids = train_ids + val_ids + test_ids
    requests = pl.DataFrame(
        {
            REQUEST_ID: all_ids,
            "query_text": [
                "alpha",
                "beta",
                "gamma",
                "delta",
                "epsilon",
                "alpha beta",
                "zeta",
                "eta",
            ],
        }
    )
    catalog = pl.DataFrame(
        {
            ITEM_ID: ["i1", "i2", "i3", "i4", "i5"],
            "title": [
                "alpha item",
                "beta item",
                "gamma item",
                "delta epsilon",
                "alpha beta gamma",
            ],
        }
    )
    splits = pl.DataFrame(
        {
            REQUEST_ID: all_ids,
            "split": ["train"] * 4 + ["validation"] * 2 + ["test"] * 2,
        }
    )
    judgment_rows = []
    for rid in train_ids + val_ids + test_ids:
        for pos, iid in enumerate(["i1", "i2", "i3", "i4", "i5"]):
            label = 2 if pos == 0 else (1 if pos == 1 else 0)
            judgment_rows.append((rid, iid, label))
    judgments = pl.DataFrame(
        judgment_rows,
        schema={REQUEST_ID: pl.String, ITEM_ID: pl.String, LABEL: pl.Int64},
        orient="row",
    ).with_columns(
        pl.col(REQUEST_ID)
        .replace_strict(
            {rid: "train" for rid in train_ids}
            | {rid: "validation" for rid in val_ids}
            | {rid: "test" for rid in test_ids}
        )
        .alias("split")
    )
    request_vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, -1.0],
            [0.8, 0.2],
            [-0.5, 1.0],
            [0.3, 0.3],  # test request: must never be encoded
            [0.7, 0.1],
        ],
        dtype=np.float64,
    )
    item_ids = ["i1", "i2", "i3", "i4", "i5"]
    item_vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.5, 0.5],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.6, 0.8],
        ],
        dtype=np.float64,
    )
    _write_vectors(
        tmp_path / "queries.parquet",
        REQUEST_ID,
        all_ids[:6],
        request_vectors[:6],
    )
    _write_vectors(tmp_path / "items.parquet", ITEM_ID, item_ids, item_vectors)
    dataset = SimpleNamespace(requests=requests, catalog=catalog)
    prepared = SimpleNamespace(
        adapter="synthetic",
        task="search",
        dataset=dataset,
        request_splits=splits,
        judgments=judgments,
        debug=False,
        split_seed=42,
        split_id=splits_checksum(splits),
        source_mode="synthetic",
        raw_fingerprint="synthetic",
        split_fractions=(0.6, 0.2, 0.2),
        debug_fraction=0.1,
    )
    return prepared


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_hybrid_stages_import_mode_replay_and_guards(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path)
    _validate_hybrid(cfg)
    prepared = _make_prepared(tmp_path)
    root = tmp_path / "outputs" / "full" / "run1"

    gen = run_hybrid(cfg, prepared, stage="generate")
    assert gen["output_dir"] == root
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    assert meta["vectors_provenance"]["mode"] == "import"
    assert meta["generation_backend"] == {"mode": "import", "torch_used": False}
    assert meta["test_used"] is False
    assert meta["n_train_requests"] == 4
    assert meta["n_validation_requests"] == 2
    train_req = pl.read_parquet(root / "requests_train.parquet")
    val_req = pl.read_parquet(root / "requests_validation.parquet")
    assert set(train_req[REQUEST_ID].to_list()) == {"r1", "r2", "r3", "r4"}
    assert set(val_req[REQUEST_ID].to_list()) == {"v1", "v2"}
    assert "t1" not in set(train_req[REQUEST_ID].to_list()) | set(
        val_req[REQUEST_ID].to_list()
    )
    assert (root / "config.yaml").is_file()

    # occupied root must not be replaced
    metadata_hash = _sha(root / "metadata.json")
    with pytest.raises(FileExistsError):
        run_hybrid(cfg, prepared, stage="generate")
    with pytest.raises(FileExistsError):
        run_hybrid(cfg, prepared, stage="all")
    assert _sha(root / "metadata.json") == metadata_hash

    ret = run_hybrid(cfg, None, stage="retrieve")
    meta = ret["metadata"]
    assert meta["bm25_train_match"]["status"] == "not_configured"
    assert meta["faiss_index"]["faiss_import_ok"] is True
    for name in (
        "bm25_train.parquet",
        "dense_train.parquet",
        "bm25_validation.parquet",
        "dense_validation.parquet",
    ):
        assert (root / name).is_file()
    dense_train = pl.read_parquet(root / "dense_train.parquet")
    assert dense_train.height > 0 and "label" not in dense_train.columns

    fus = run_hybrid(cfg, None, stage="fusion")
    assert "rrf_union_train_sha256" in fus["metadata"]["fusion_checksums"]
    assert (root / "rrf_train.parquet").is_file()
    assert (root / "rrf_validation.parquet").is_file()
    assert (root / "rrf_50_50_train.parquet").is_file()
    assert not (root / "rrf_50_50_validation.parquet").exists()
    # saved RRF matches independent reference over saved lists
    bm = pl.read_parquet(root / "bm25_train.parquet")
    dn = pl.read_parquet(root / "dense_train.parquet")
    rr = pl.read_parquet(root / "rrf_train.parquet")
    scores = {}
    for frame in (bm, dn):
        for qid, iid, rank in frame.select(
            [REQUEST_ID, ITEM_ID, "source_rank"]
        ).iter_rows():
            scores.setdefault(qid, {})
            scores[qid][iid] = scores[qid].get(iid, 0.0) + 1.0 / (60 + rank)
    for (qid,), group in rr.group_by(REQUEST_ID):
        ref = sorted(scores.get(qid, {}).items(), key=lambda kv: (-kv[1], kv[0]))[:100]
        expected_items = [iid for iid, _ in ref]
        got = group.sort("source_rank")
        assert got[ITEM_ID].to_list() == expected_items
        assert np.allclose(
            got["source_score"].to_numpy(), [score for _, score in ref]
        )

    # tampered candidate is rejected and root is not modified
    bad_root = tmp_path / "bad"
    shutil.copytree(root, bad_root)
    bad_dense = pl.read_parquet(bad_root / "dense_train.parquet").with_columns(
        (-pl.col("source_score")).alias("source_score")
    )
    bad_dense.write_parquet(bad_root / "dense_train.parquet")
    before = {p.name: _sha(p) for p in bad_root.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="dense_train.parquet checksum mismatch"):
        run_hybrid(cfg, None, stage="fusion", output_dir=bad_root)
    after = {p.name: _sha(p) for p in bad_root.iterdir() if p.is_file()}
    assert before == after

    # evaluate must work from saved lists without external vectors/model/FAISS
    (tmp_path / "queries.parquet").unlink()
    (tmp_path / "items.parquet").unlink()
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name.split(".")[0] in ("faiss", "torch", "sentence_transformers"):
            raise AssertionError(f"unexpected import during evaluate: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    ev = run_hybrid(cfg, None, stage="evaluate")
    monkeypatch.setattr(builtins, "__import__", real_import)
    train_summary = json.loads((root / "train_summary.json").read_text(encoding="utf-8"))
    val_summary = json.loads(
        (root / "validation" / "validation_summary.json").read_text(encoding="utf-8")
    )
    assert train_summary["metadata"]["test_used"] is False
    assert val_summary["metadata"]["previously_used"] is True
    assert val_summary["metadata"]["test_used"] is False
    assert {r["method"] for r in train_summary["records"]} == {
        "bm25",
        "dense",
        "rrf",
        "rrf_50_50",
    }
    assert {r["method"] for r in val_summary["records"]} == {"bm25", "dense", "rrf"}
    assert {r["k"] for r in train_summary["records"]} == {10, 100}
    assert all(r["n_total"] == 4 for r in train_summary["records"])
    assert "exclusions" in train_summary["records"][0]
    boot = json.loads((root / "train_bootstrap.json").read_text(encoding="utf-8"))
    assert len(boot["comparisons"]) == 18
    assert all(c["n_boot"] == 10000 and c["seed"] == 42 for c in boot["comparisons"])
    val_boot = json.loads(
        (root / "validation" / "validation_bootstrap.json").read_text(encoding="utf-8")
    )
    assert len(val_boot["comparisons"]) == 12
    for key in (
        "bm25_only_exact",
        "dense_only_exact",
        "shared_exact",
        "rrf_gained_exact_vs_bm25",
        "rrf_lost_exact_vs_bm25",
        "rrf_rescued_queries",
        "rrf_lost_queries",
    ):
        assert key in train_summary["complementarity"]
    assert set(train_summary["exact_diagnostics"]) == {
        "bm25",
        "dense",
        "rrf",
        "rrf_50_50",
    }
    assert train_summary["candidate_sizes"]["max_input_pairs_per_request"] == 200
    assert "rrf_union_train" in train_summary["candidate_sizes"]
    assert ev.get("train_records")

    # repeat evaluate: reports identical bytes, candidate lists untouched
    report_files = [
        "train_summary.json",
        "train_bootstrap.json",
        "train_table.parquet",
        "train_per_request.parquet",
        "validation/validation_summary.json",
        "validation/validation_bootstrap.json",
        "validation/validation_table.parquet",
        "validation/validation_per_request.parquet",
    ]
    before_reports = {name: _sha(root / name) for name in report_files}
    before_candidates = {
        name: _sha(root / name)
        for name in (
            "bm25_train.parquet",
            "dense_train.parquet",
            "rrf_train.parquet",
            "rrf_union_train.parquet",
        )
    }
    run_hybrid(cfg, None, stage="evaluate")
    assert {name: _sha(root / name) for name in report_files} == before_reports
    assert {
        name: _sha(root / name) for name in before_candidates
    } == before_candidates

    # incompatible config rejected before changes
    cfg_changed = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg_changed.hybrid.rrf_constant = 61.0
    before_meta = _sha(root / "metadata.json")
    with pytest.raises(ValueError, match="config differs"):
        run_hybrid(cfg_changed, None, stage="evaluate")
    assert _sha(root / "metadata.json") == before_meta

    # all works for a fresh run id through a single command
    cfg_all = _make_cfg(tmp_path, run_id="run_all")
    _write_vectors(
        tmp_path / "queries.parquet",
        REQUEST_ID,
        ["r1", "r2", "r3", "r4", "v1", "v2"],
        [[1, 0], [0, 1], [1, 1], [1, -1], [0.8, 0.2], [-0.5, 1]],
    )
    _write_vectors(
        tmp_path / "items.parquet",
        ITEM_ID,
        ["i1", "i2", "i3", "i4", "i5"],
        [[1, 0], [0.5, 0.5], [-1, 0], [0, 1], [0.6, 0.8]],
    )
    all_info = run_hybrid(cfg_all, prepared, stage="all")
    all_root = tmp_path / "outputs" / "full" / "run_all"
    assert all_info["output_dir"] == all_root
    all_meta = json.loads((all_root / "metadata.json").read_text(encoding="utf-8"))
    assert "all_total_sec" in all_meta["timings"]
    assert (all_root / "train_summary.json").is_file()
    assert _sha(root / "metadata.json") == before_meta


def test_hybrid_config_profile_and_validation():
    cfg = load_config("configs/wands_hybrid.yaml")
    assert cfg.dense.mode == "generate"
    assert cfg.hybrid.input_rank_limit == 100
    assert cfg.hybrid.rrf_top_k == 100
    # old profiles still load
    assert load_config("configs/wands_benchmark.yaml").benchmark.run_id
    assert load_config("configs/wands_features.yaml").feature_experiment.run_id

    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.metrics.protocols.judged_pool = ["ndcg"]
    with pytest.raises(ValueError, match="judged_pool"):
        _validate_hybrid(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.dense.query_prefix = "wrong"
    with pytest.raises(ValueError, match="query_prefix"):
        _validate_hybrid(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.hybrid.input_rank_limit = 50
    with pytest.raises(ValueError, match="retrieval.k"):
        _validate_hybrid(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.dense.mode = "import"
    bad.dense.query_vectors_path = None
    with pytest.raises(TypeError, match="query_vectors_path"):
        _validate_hybrid(bad)


def test_missing_validation_union_fails_before_publication(tmp_path):
    cfg = _make_cfg(tmp_path)
    root = run_hybrid(cfg, _make_prepared(tmp_path))["output_dir"]
    (root / "rrf_union_validation.parquet").unlink()
    before = _sha(root / "metadata.json")
    with pytest.raises(FileNotFoundError, match="rrf_union_validation"):
        run_hybrid(cfg, stage="evaluate")
    assert _sha(root / "metadata.json") == before


def test_retrieve_cannot_change_existing_fusion_inputs(tmp_path, monkeypatch):
    from src import hybrid

    cfg = _make_cfg(tmp_path)
    root = run_hybrid(cfg, _make_prepared(tmp_path))["output_dir"]
    before = {p: _sha(p) for p in root.rglob("*") if p.is_file()}
    real_retrieve = hybrid.dense_retrieve

    def changed(*args, **kwargs):
        return real_retrieve(*args, **kwargs).with_columns(pl.col("source_score") * 0.9)

    monkeypatch.setattr(hybrid, "dense_retrieve", changed)
    with pytest.raises(ValueError, match="candidate_checksums changed"):
        run_hybrid(cfg, stage="retrieve")
    assert {p: _sha(p) for p in root.rglob("*") if p.is_file()} == before


def test_hybrid_exact_threshold(tmp_path):
    cfg = _make_cfg(tmp_path)
    cfg.metrics.min_label = 1
    with pytest.raises(ValueError, match="min_label"):
        _validate_hybrid(cfg)


def test_diagnostics_limit_recall_to_100():
    from src.hybrid import _exact_diagnostics

    judgments = pl.DataFrame({REQUEST_ID: ["q"], ITEM_ID: ["x"], LABEL: [2]})
    diag = _exact_diagnostics(judgments, {"q": {"x": (101, 0.1)}})
    assert diag["recall_100"] == 0.0
    assert diag["exact_pairs_found"] == 1


def test_fusion_retains_bm25_positive_score_contract():
    zero = _candidate_frame([("q", "a", 1, 0.0)], "bm25")
    with pytest.raises(ValueError, match="positive"):
        fuse_rrf(zero, _candidate_frame([], "dense"))
