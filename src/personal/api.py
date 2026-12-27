"""API инференса personal (расширение 15): FastAPI поверх PersonalInferencePack."""

from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl
from omegaconf import OmegaConf

from src.personal.inference import PersonalInferencePack

REQUEST_ID = "request_id"


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


def validate_personal_api_config(root) -> dict:
    data = root if isinstance(root, dict) else OmegaConf.to_container(root, resolve=True)
    _require("personal_api" in data, "missing personal_api section")
    for other in ("retailrocket", "personal", "personal_optuna", "personal_analysis",
                  "compare", "data", "retrieval", "metrics", "model", "search",
                  "feature_experiment", "benchmark", "hybrid", "rerank", "policies"):
        _require(other not in data, f"personal_api cannot contain '{other}'")
    general = data.get("general")
    _require(isinstance(general, dict), "general section required")
    _require(type(general.get("seed")) is int and 0 <= general["seed"] < 2**32,
             "general.seed invalid")
    _require(type(general.get("debug")) is bool, "general.debug must be bool")
    pa = data.get("personal_api")
    _require(hasattr(pa, "get"), "personal_api must be a mapping")
    run_dir = pa.get("personal_run")
    _require(isinstance(run_dir, str) and run_dir.strip(),
             "personal_api.personal_run invalid")
    date = pa.get("date")
    _require(isinstance(date, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", date),
             "personal_api.date must be YYYY-MM-DD")
    host = pa.get("host", "127.0.0.1")
    _require(isinstance(host, str) and host.strip(), "personal_api.host invalid")
    port = pa.get("port", 8000)
    _require(type(port) is int and 1 <= port <= 65535, "personal_api.port invalid")
    max_requests = pa.get("max_requests", 1000)
    _require(type(max_requests) is int and 1 <= max_requests <= 10000,
             "personal_api.max_requests invalid")
    return {
        "general": {"seed": int(general["seed"]), "debug": bool(general["debug"])},
        "personal_run": str(run_dir),
        "date": str(date),
        "host": str(host),
        "port": int(port),
        "max_requests": int(max_requests),
    }


def create_app(cfg):
    """Создать FastAPI-приложение с уже проверенным pack в памяти."""
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "personal API requires optional fastapi/uvicorn: "
            "pip install fastapi==0.168.4 uvicorn==0.58.0"
        ) from exc
    from starlette.concurrency import run_in_threadpool

    normalized = validate_personal_api_config(
        OmegaConf.to_container(cfg, resolve=True) if hasattr(cfg, "keys") else cfg
    )
    run_dir = Path(normalized["personal_run"].replace("\\", "/"))
    pack = PersonalInferencePack.load(run_dir, date=normalized["date"])
    slice_dir = Path(pack.manifest.slice_dir)
    requests = pl.read_parquet(slice_dir / "requests.parquet", columns=[REQUEST_ID])
    known_ids = set(str(x) for x in requests[REQUEST_ID].to_list())
    app = FastAPI(title="Ranking Pipeline personal inference", version="1.0")

    @app.get("/health")
    def health():
        manifest = pack.manifest.to_dict()
        return {
            "status": "ok",
            "run_id": manifest["run_id"],
            "tag": manifest["tag"],
            "cutoff_utc": manifest["cutoff_utc"],
            "feature_schema_version": manifest["feature_schema_version"],
            "feature_names": manifest["feature_names"],
            "list_size": manifest["list_size"],
            "model_sha256": manifest["model_sha256"],
            "als_metadata_sha256": manifest["als_metadata_sha256"],
            "ranker_metadata_sha256": manifest["ranker_metadata_sha256"],
            "known_requests": len(known_ids),
            "test_used": False,
            "judgments_not_read": True,
        }

    @app.post("/rank")
    def rank(payload: dict):
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="body must be a JSON object")
        request_ids = payload.get("request_ids")
        if not isinstance(request_ids, list) or not request_ids:
            raise HTTPException(status_code=400, detail="request_ids must be a non-empty list")
        if len(request_ids) > normalized["max_requests"]:
            raise HTTPException(
                status_code=400,
                detail=f"too many request_ids (max {normalized['max_requests']})",
            )
        cleaned = []
        seen = set()
        for rid in request_ids:
            if not isinstance(rid, str) or not rid.strip() or len(rid) > 256:
                raise HTTPException(status_code=400, detail="invalid request_id")
            if rid in seen:
                raise HTTPException(status_code=400, detail=f"duplicate request_id: {rid}")
            if rid not in known_ids:
                raise HTTPException(status_code=400, detail=f"unknown request_id: {rid}")
            seen.add(rid)
            cleaned.append(rid)
        try:
            ranked = pack.predict_slice(request_ids=cleaned)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        grouped: dict[str, list[dict]] = {rid: [] for rid in cleaned}
        for row in ranked.select(
            [REQUEST_ID, "item_id", "final_rank", "ranker_score", "origin"]
        ).sort([REQUEST_ID, "final_rank"]).iter_rows(named=True):
            grouped[str(row[REQUEST_ID])].append({
                "item_id": row["item_id"],
                "final_rank": int(row["final_rank"]),
                "ranker_score": float(row["ranker_score"]),
                "origin": row["origin"],
            })
        return {
            "run_id": pack.manifest.run_id,
            "tag": pack.manifest.tag,
            "cutoff_utc": pack.manifest.cutoff_utc,
            "model_sha256": pack.manifest.model_sha256,
            "requests": [
                {"request_id": rid, "items": grouped[rid]} for rid in cleaned
            ],
            "test_used": False,
            "judgments_not_read": True,
        }

    return app


def serve_personal_api(cfg) -> None:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "personal API requires optional uvicorn: pip install uvicorn==0.58.0"
        ) from exc
    normalized = validate_personal_api_config(
        OmegaConf.to_container(cfg, resolve=True) if hasattr(cfg, "keys") else cfg
    )
    app = create_app(cfg)
    uvicorn.run(
        app,
        host=normalized["host"],
        port=normalized["port"],
        log_level="info",
    )


__all__ = ["validate_personal_api_config", "create_app", "serve_personal_api"]
