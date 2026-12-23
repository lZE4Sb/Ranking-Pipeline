"""Тесты персональных рекомендаций RetailRocket: ALS, гибрид, кандидаты (12a)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf
from scipy.sparse import csr_matrix

from main import _validate_personal, load_config
from src.personal.als import ALSModel, exact_topk, load_snapshot
from src.personal.pipeline import (
    PERSONAL_CANDIDATE_COLUMNS,
    _generate_als_chunk,
    run_personal,
)
from src.retailrocket.pipeline import run_retailrocket
from tests.test_retailrocket import T, _cfg as _rr_cfg, _personal_events, _write_csv


def _slice(tmp_path: Path, events=None, *, run_id="rr_slice", task="personal") -> Path:
    events = _personal_events() if events is None else events
    raw = _write_csv(tmp_path / f"{run_id}.csv", events)
    cfg = _rr_cfg(tmp_path, raw, task, run_id=run_id)
    run_retailrocket(cfg, stage="prepare")
    return tmp_path / "out" / "personal" / "full" / run_id


def _pcfg(tmp_path: Path, slices: list[dict], **overrides):
    personal = {
        "output_root": str(tmp_path / "pout"),
        "run_id": "p_test_01",
        "history_days": 28,
        "list_size": 100,
        "chunk_size": 2,
        "sources": [
            "pop",
            "recent_then_pop",
            "novel_only_pop",
            "als",
            "hybrid",
            "novel_als",
        ],
        "slices": slices,
        "als": {
            "factors": 4,
            "regularization": 0.1,
            "alpha": 1.0,
            "iterations": 2,
            "random_state": 42,
            "num_threads": 2,
            "use_cg": True,
        },
        "metrics": {"ks": [10, 100], "min_label": 1},
    }
    personal.update(overrides)
    cfg = OmegaConf.create(
        {"general": {"seed": 42, "debug": False}, "personal": personal}
    )
    _validate_personal(cfg)
    return cfg


def test_exact_topk_ties_banned_and_empty():
    scores = np.array([1.0, 2.0, 2.0, 0.0, 2.0], dtype=np.float32)
    ids, vals = exact_topk(scores, 2)
    assert ids.tolist() == [1, 2]
    assert vals.tolist() == [2.0, 2.0]
    ids, _ = exact_topk(scores, 2, banned={1, 2})
    assert ids.tolist() == [4, 0]
    ids, _ = exact_topk(np.empty(0, dtype=np.float32), 5)
    assert ids.size == 0
    ids, _ = exact_topk(scores, 0)
    assert ids.size == 0


def test_personal_controls_match_stage11_and_chunk_invariance(tmp_path):
    slice_dir = _slice(tmp_path)
    base = {
        "slice_dir": str(slice_dir),
        "split": "train",
        "cutoff_utc": "2015-08-03T00:00:00Z",
    }
    cfg = _pcfg(tmp_path, [base], chunk_size=1, run_id="p_small")
    info = run_personal(cfg, stage="all")
    root = info["output_dir"] / "2015-08-03_train"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["test_used"] is False
    assert summary["invariants"]["judgments_not_read_by_als_or_retrieve"] is True
    assert summary["sources"]["recent_then_pop"]["n_unreachable"] > 0
    assert summary["sources"]["recent_then_pop"]["n_scored"] == 3

    rr_cfg = _rr_cfg(tmp_path, tmp_path / "rr_slice.csv", "personal", run_id="rr_cmp", chunk_size=1)
    run_retailrocket(rr_cfg, stage="all")
    rr_cand = pl.read_parquet(
        tmp_path / "out" / "personal" / "full" / "rr_cmp" / "candidates.parquet"
    )
    personal_cand = pl.read_parquet(root / "candidates.parquet")
    for source in ("pop", "recent_then_pop", "novel_only_pop"):
        a = rr_cand.filter(pl.col("source") == source).select(
            ["request_id", "item_id", "final_rank"]
        ).sort(["request_id", "final_rank"])
        b = personal_cand.filter(pl.col("source") == source).select(
            ["request_id", "item_id", "final_rank"]
        ).sort(["request_id", "final_rank"])
        assert a.equals(b)
    rr_summary = json.loads(
        (tmp_path / "out" / "personal" / "full" / "rr_cmp" / "summary.json").read_text()
    )["sources"]
    for source in ("pop", "recent_then_pop", "novel_only_pop"):
        assert (
            abs(summary["sources"][source]["recall_10"] - rr_summary[source]["recall_10"])
            < 1e-12
        )

    # ALS/hybrid/novel_als: уникальные ID, бюджет 100, ранги 1..n, без null.
    assert set(personal_cand["source"].unique()) == {
        "pop",
        "recent_then_pop",
        "novel_only_pop",
        "als",
        "hybrid",
        "novel_als",
    }
    assert personal_cand.columns == PERSONAL_CANDIDATE_COLUMNS
    grouped = personal_cand.group_by(["request_id", "source"]).agg(
        pl.len().alias("n"),
        pl.col("final_rank").min().alias("lo"),
        pl.col("final_rank").max().alias("hi"),
        pl.col("final_rank").n_unique().alias("ur"),
        pl.col("item_id").n_unique().alias("ui"),
    )
    assert grouped.filter(
        (pl.col("n") > 100)
        | (pl.col("lo") != 1)
        | (pl.col("hi") != pl.col("n"))
        | (pl.col("ur") != pl.col("n"))
        | (pl.col("ui") != pl.col("n"))
    ).is_empty()
    assert personal_cand.null_count().to_numpy().sum() == 0

    # chunk_size=100 даёт те же списки и метрики.
    cfg2 = _pcfg(tmp_path, [base], chunk_size=100, run_id="p_big")
    info2 = run_personal(cfg2, stage="all")
    root2 = info2["output_dir"] / "2015-08-03_train"
    cand2 = pl.read_parquet(root2 / "candidates.parquet")
    # GEMV и GEMM могут различаться на несколько единиц младшего разряда.
    order = ["request_id", "source", "final_rank"]
    floats = ["source_score", "origin_score", "als_dot"]
    left, right = personal_cand.sort(order), cand2.sort(order)
    assert left.drop(floats).equals(right.drop(floats))
    for name in floats:
        np.testing.assert_allclose(
            left[name].to_numpy(), right[name].to_numpy(),
            rtol=0, atol=2e-7, equal_nan=False,
        )
    s2 = json.loads((root2 / "summary.json").read_text())
    for source in summary["sources"]:
        assert abs(
            summary["sources"][source]["recall_10"]
            - s2["sources"][source]["recall_10"]
        ) < 1e-12

    # ALS metadata: размеры и nnz совпадают со срезом; повторный evaluate стабилен.
    import hashlib

    meta = json.loads((root / "als" / "metadata.json").read_text())
    assert meta["users"] == 5 and meta["items"] == 9 and meta["nnz"] > 0
    assert meta["test_used"] is False
    reports = ["metrics.json", "summary.json", "per_request.parquet"]
    before = {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in reports}
    run_personal(cfg, stage="evaluate")
    assert {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in reports} == before


def test_personal_missing_judgments_and_tamper_checks(tmp_path):
    slice_dir = _slice(tmp_path)
    base = {
        "slice_dir": str(slice_dir),
        "split": "train",
        "cutoff_utc": "2015-08-03T00:00:00Z",
    }
    cfg = _pcfg(tmp_path, [base], run_id="p_nolabels")
    root = tmp_path / "pout" / "full" / "p_nolabels"
    run_personal(cfg, stage="prepare")
    judgments = slice_dir / "judgments.parquet"
    backup = slice_dir / "judgments.bak"
    judgments.rename(backup)
    try:
        run_personal(cfg, stage="als")
        run_personal(cfg, stage="retrieve")
        assert (root / "2015-08-03_train" / "candidates.parquet").exists()
    finally:
        backup.rename(judgments)
    run_personal(cfg, stage="evaluate")
    assert (root / "2015-08-03_train" / "summary.json").exists()

    # Подмена фактора и истории должна давать понятную ошибку.
    als_dir = root / "2015-08-03_train" / "als"
    factors = np.load(als_dir / "item_factors.npy")
    np.save(als_dir / "item_factors.npy", factors + 1.0)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_snapshot(als_dir)


def test_personal_unknown_user_and_empty_catalog_fallback(tmp_path):
    slice_dir = _slice(tmp_path)
    base = {
        "slice_dir": str(slice_dir),
        "split": "train",
        "cutoff_utc": "2015-08-03T00:00:00Z",
    }
    cfg = _pcfg(tmp_path, [base], run_id="p_fb")
    info = run_personal(cfg, stage="all")
    root = info["output_dir"] / "2015-08-03_train"
    model = load_snapshot(root / "als")

    # Неизвестный пользователь: явный fallback на pop.
    chunk = pl.DataFrame(
        {
            "request_id": ["personal:unknown"],
            "task": ["personal"],
            "user_id": ["unknown_user"],
            "as_of": [T],
            "snapshot_ts": [T],
            "anchor_item_id": [None],
        },
        schema={
            "request_id": pl.String,
            "task": pl.String,
            "user_id": pl.String,
            "as_of": pl.Int64,
            "snapshot_ts": pl.Int64,
            "anchor_item_id": pl.String,
        },
    )
    from src.retailrocket.sources import build_index

    history = pl.read_parquet(slice_dir / "history_events.parquet")
    index = build_index(
        history, chunk, {"task": "personal", "cutoff_ms": T, "list_size": 100}
    )
    scores = np.zeros((1, len(model.item_ids)), dtype=np.float32)
    frame = _generate_als_chunk(
        chunk,
        model=model,
        scores=scores,
        index=index,
        recents_by_user={},
        sources=["als", "hybrid", "novel_als"],
        list_size=100,
    )
    assert set(frame.filter(pl.col("source") == "als")["fallback_reason"]) == {
        "unknown_user"
    }
    assert set(frame.filter(pl.col("source") == "als")["origin"]) == {"pop_fallback"}
    assert frame.filter(pl.col("source") == "als")["item_id"].to_list() == index[
        "pop_items"
    ][:100]
    assert set(frame.filter(pl.col("source") == "novel_als")["origin"]) == {
        "pop_filtered_fallback"
    }
    assert set(frame.filter(pl.col("source") == "hybrid")["origin"]) == {
        "pop_fallback"
    }

    # Неизвестный товар не попадает в выдачу, но остаётся в знаменателе.
    judgments = pl.read_parquet(slice_dir / "judgments.parquet")
    assert "iUnknown" not in judgments["item_id"].to_list()
    # Пустой каталог/модель: короткий пустой список без ошибок.
    empty_model = ALSModel(
        users=pl.DataFrame(schema={"user_id": pl.String, "uid": pl.Int64}),
        items=pl.DataFrame(schema={"item_id": pl.String, "iid": pl.Int64}),
        user_ids=(),
        item_ids=(),
        user_to_uid={},
        item_to_uid={},
        user_factors=np.zeros((0, 4), dtype=np.float32),
        item_factors=np.zeros((0, 4), dtype=np.float32),
        matrix=csr_matrix((0, 0), dtype=np.float32),
        metadata={"users": 0, "items": 0, "nnz": 0},
    )
    empty_index = {
        "pop": pl.DataFrame(schema={"item_id": pl.String}),
        "pop_items": [],
        "pop_scores": [],
    }
    empty = _generate_als_chunk(
        chunk,
        model=empty_model,
        scores=np.zeros((1, 0), dtype=np.float32),
        index=empty_index,
        recents_by_user={},
        sources=["als", "hybrid", "novel_als"],
        list_size=100,
    )
    assert empty.height == 0


def test_personal_config_validation_and_wands_unaffected(tmp_path):
    assert load_config("configs/personal_train.yaml").personal.run_id
    assert load_config("configs/wands_policies.yaml").policies.run_id
    cfg = load_config("configs/personal_train.yaml")
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.personal.list_size = 101
    with pytest.raises(ValueError, match="list_size"):
        _validate_personal(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.personal.sources = ["pop", "recent_then_pop"]
    with pytest.raises(ValueError, match="hybrid"):
        _validate_personal(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.personal.slices[0].cutoff_utc = "2015-09-07T00:00:00Z"
    with pytest.raises(ValueError, match="test"):
        _validate_personal(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.retailrocket = bad.personal
    with pytest.raises(ValueError, match="retailrocket"):
        _validate_personal(bad)
