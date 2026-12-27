"""Тесты расширения 15: FastAPI-обёртка PersonalInferencePack."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from main import load_config
from src.personal.api import create_app, validate_personal_api_config
from src.personal.pipeline import run_personal
from tests.test_personal import _pcfg
from tests.test_personal_ranking import _model_cfg, _two_train_slices


def _api_cfg(tmp_path: Path, run_dir: Path, **overrides):
    pa = {
        "personal_run": str(run_dir),
        "date": "2015-08-10",
        "host": "127.0.0.1",
        "port": 8000,
        "max_requests": 1,
    }
    pa.update(overrides)
    return OmegaConf.create({
        "general": {"seed": 42, "debug": False},
        "personal_api": pa,
    })


def test_personal_api_health_rank_errors_and_no_judgments(tmp_path):
    slices = _two_train_slices(tmp_path)
    cfg_run = _pcfg(tmp_path, slices, model=_model_cfg(), run_id="p_api_run")
    run_dir = run_personal(cfg_run, stage="all")["output_dir"]
    tag = "2015-08-10_train"
    requests = pl.read_parquet(
        Path(slices[1]["slice_dir"]) / "requests.parquet", columns=["request_id"]
    )["request_id"].to_list()
    assert len(requests) >= 2
    rid0, rid1 = sorted(requests)[:2]
    # judgments не читаются при создании приложения и ранжировании.
    slice_dir = Path(slices[1]["slice_dir"])
    judgments = slice_dir / "judgments.parquet"
    backup = slice_dir / "judgments.bak"
    judgments.rename(backup)
    try:
        api_cfg = _api_cfg(tmp_path, run_dir, max_requests=1)
        validate_personal_api_config(api_cfg)
        client = TestClient(create_app(api_cfg))
        health = client.get("/health")
        assert health.status_code == 200
        h = health.json()
        assert h["status"] == "ok"
        assert h["feature_schema_version"] == "personal_v1"
        assert h["test_used"] is False
        assert h["judgments_not_read"] is True
        first = client.post("/rank", json={"request_ids": [rid0]})
        assert first.status_code == 200, first.text
        data = first.json()
        assert data["test_used"] is False
        assert len(data["requests"]) == 1
        items = data["requests"][0]["items"]
        assert items
        assert [x["final_rank"] for x in items] == list(range(1, len(items) + 1))
        assert len({x["item_id"] for x in items}) == len(items)
        # Детерминированность и совпадение с сохранённой выдачей.
        second = client.post("/rank", json={"request_ids": [rid0]})
        assert second.json() == data
        saved = pl.read_parquet(run_dir / tag / "ranked_candidates.parquet").filter(
            pl.col("request_id") == rid0
        ).sort("final_rank")
        assert [x["item_id"] for x in items] == saved["item_id"].to_list()
        assert np.allclose(
            [x["ranker_score"] for x in items],
            saved["ranker_score"].to_numpy(),
        )
    finally:
        backup.rename(judgments)
    # Ошибки входных данных.
    client = TestClient(create_app(api_cfg))
    assert client.post("/rank", json={"request_ids": []}).status_code == 400
    assert client.post("/rank", json={"request_ids": [rid0, rid1]}).status_code == 400
    assert client.post("/rank", json={"request_ids": [rid0, rid0]}).status_code == 400
    assert client.post("/rank", json={"request_ids": ["unknown"]}).status_code == 400
    # Подмена ALS-факторов отклоняется при создании приложения.
    tampered = tmp_path / "run_tampered"
    shutil.copytree(run_dir, tampered)
    factor = tampered / tag / "als" / "item_factors.npy"
    np.save(factor, np.load(factor) + 1)
    with pytest.raises(ValueError, match="checksum mismatch"):
        create_app(_api_cfg(tmp_path, tampered))


def test_personal_api_config_validation():
    cfg = load_config("configs/personal_api.yaml")
    assert cfg.personal_api.date == "2015-08-17"
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.personal_api.date = "17.08.2015"
    with pytest.raises(ValueError, match="date"):
        validate_personal_api_config(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.personal_api.port = 70000
    with pytest.raises(ValueError, match="port"):
        validate_personal_api_config(bad)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.personal_api.max_requests = 0
    with pytest.raises(ValueError, match="max_requests"):
        validate_personal_api_config(bad)
