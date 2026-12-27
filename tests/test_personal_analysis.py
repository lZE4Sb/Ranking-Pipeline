"""Тесты этапа 14: расширенные метрики, SHAP, ошибки и инференс personal."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from src.personal.analysis import run_personal_analysis, validate_personal_analysis_config
from src.personal.extended_metrics import extended_metrics, paired_bootstrap_metric
from src.personal.inference import PersonalInferencePack
from src.personal.pipeline import run_personal
from tests.test_personal import _pcfg
from tests.test_personal_ranking import _model_cfg, _two_train_slices


def _analysis_cfg(tmp_path: Path, run_dir: Path, **overrides):
    pa = {
        "output_root": str(tmp_path / "analysis"),
        "run_id": "p_analysis_test",
        "personal_run": str(run_dir),
        "dates": ["2015-08-03", "2015-08-10"],
        "sources": ["recent_then_pop", "hybrid", "hybrid_ranked"],
        "metrics": {"ks": [10, 100], "min_label": 1,
                    "precision_k": 10, "map_k": 100},
        "shap": {"sample_requests": 5, "seed": 42},
        "inference_check": {"sample_requests": 5},
    }
    pa.update(overrides)
    return OmegaConf.create({
        "general": {"seed": 42, "debug": False},
        "personal_analysis": pa,
    })


def test_extended_metrics_known_values_and_bootstrap():
    ids = ["q1", "q2"]
    candidates = pl.DataFrame({
        "request_id": ["q1", "q1", "q1", "q2"],
        "item_id": ["a", "b", "c", "a"],
        "final_rank": [1, 2, 3, 1],
    })
    judgments = pl.DataFrame({
        "request_id": ["q1", "q1", "q2"],
        "item_id": ["a", "c", "b"],
        "label": [3, 1, 2],
    })
    history = pl.DataFrame({
        "user_id": ["u1", "u1", "u2"],
        "item_id": ["a", "c", "a"],
        "event_type": ["viewed", "viewed", "viewed"],
        "ts": [1, 2, 3],
    })
    requests = pl.DataFrame({"request_id": ["q1", "q2"], "user_id": ["u1", "u2"]})
    metrics, per = extended_metrics(
        ids, candidates, judgments, history=history, requests=requests,
        catalog_size=4, ks=(10, 100), precision_k=2, map_k=10,
    )
    assert metrics["n_requests"] == 2
    assert metrics["ndcg_10"] is not None
    assert metrics["precision_10"] == pytest.approx((1 / 2 + 0 / 2) / 2)
    assert metrics["map_100"] is not None
    assert metrics["coverage"] == pytest.approx(3 / 4)
    assert metrics["novelty"] is not None
    assert metrics["novel_item_share"] is not None
    assert per.height == 2
    st = paired_bootstrap_metric(np.array([0.0, 1.0]), np.array([1.0, 1.0]), n_boot=1000)
    assert st["delta"] == pytest.approx(0.5)
    assert st["n_pairs"] == 2


def test_personal_inference_pack_matches_saved_without_judgments(tmp_path):
    slices = _two_train_slices(tmp_path)
    cfg = _pcfg(tmp_path, slices, model=_model_cfg(), run_id="p_infer")
    info = run_personal(cfg, stage="all")
    run_dir = info["output_dir"]
    tag = "2015-08-10_train"
    slice_dir = Path(slices[1]["slice_dir"])
    judgments = slice_dir / "judgments.parquet"
    backup = slice_dir / "judgments.bak"
    judgments.rename(backup)
    try:
        pack = PersonalInferencePack.load(run_dir, date="2015-08-10")
        pred_a = pack.predict_slice()
        pred_b = pack.predict_slice()
        assert pred_a.equals(pred_b)
        assert pack.manifest.to_dict()["judgments_not_read"] is True
        saved = pl.read_parquet(run_dir / tag / "ranked_candidates.parquet")
        left = saved.select(["request_id", "item_id", "final_rank", "ranker_score"]).sort(
            ["request_id", "item_id"]
        )
        right = pred_a.select(["request_id", "item_id", "final_rank", "ranker_score"]).sort(
            ["request_id", "item_id"]
        )
        assert left.select(["request_id", "item_id"]).equals(
            right.select(["request_id", "item_id"])
        )
        assert left["final_rank"].to_list() == right["final_rank"].to_list()
        assert np.allclose(left["ranker_score"].to_numpy(),
                           right["ranker_score"].to_numpy(), atol=1e-12)
    finally:
        backup.rename(judgments)
    # Подмена фактора ALS должна отклоняться.
    tampered = tmp_path / "run_tampered"
    shutil.copytree(run_dir, tampered)
    factor = tampered / tag / "als" / "item_factors.npy"
    np.save(factor, np.load(factor) + 1)
    with pytest.raises(ValueError, match="checksum mismatch"):
        PersonalInferencePack.load(tampered, date="2015-08-10")


def test_personal_analysis_report_shap_errors_and_inference(tmp_path):
    slices = _two_train_slices(tmp_path)
    cfg = _pcfg(tmp_path, slices, model=_model_cfg(), run_id="p_analyze_run")
    run_dir = run_personal(cfg, stage="all")["output_dir"]
    acfg = _analysis_cfg(tmp_path, run_dir)
    validate_personal_analysis_config(acfg)
    info = run_personal_analysis(acfg, stage="analyze")
    out = info["output_dir"]
    for name in ("extended_metrics.json", "comparisons.json", "error_analysis.json",
                 "shap.json", "inference_check.json", "per_request_extended.parquet",
                 "report.md", "manifest.json"):
        assert (out / name).is_file()
    ext = json.loads((out / "extended_metrics.json").read_text(encoding="utf-8"))
    m = ext["2015-08-10"]["hybrid"]
    for key in ("ndcg_10", "ndcg_100", "precision_10", "map_100",
                "coverage", "novelty", "novel_item_share", "recall_100"):
        assert key in m
    comps = json.loads((out / "comparisons.json").read_text(encoding="utf-8"))
    assert "recent_then_pop_to_hybrid" in comps
    assert "hybrid_to_hybrid_ranked" in comps
    err = json.loads((out / "error_analysis.json").read_text(encoding="utf-8"))
    assert "2015-08-10" in err["by_date"]
    assert "no_hit100" in err["by_date"]["2015-08-10"]["hybrid"]
    shap = json.loads((out / "shap.json").read_text(encoding="utf-8"))
    assert shap["2015-08-10"]["status"] == "ok"
    assert len(shap["2015-08-10"]["feature_names"]) == len(PERSONAL_FEATURES)
    inf = json.loads((out / "inference_check.json").read_text(encoding="utf-8"))
    assert inf["status"] == "ok"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["test_used"] is False
    assert manifest["validation_used"] is False
    # Validation-дата запрещена в 14.
    bad = OmegaConf.create(OmegaConf.to_container(acfg, resolve=True))
    bad.personal_analysis.dates = ["2015-08-24"]
    with pytest.raises(ValueError, match="dates"):
        validate_personal_analysis_config(bad)


PERSONAL_FEATURES = [
    "hybrid_rank", "recent_rank0", "views_users_log", "als_dot", "seen",
    "days_since_last", "events_ui", "max_action_ui", "n_user_items",
    "als_unseen_rank0", "is_pop_backfill",
]
