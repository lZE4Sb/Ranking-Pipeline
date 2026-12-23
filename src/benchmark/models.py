"""Адаптеры пяти моделей benchmark A с общим интерфейсом fit/predict/save/load."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from src.data.contracts import LABEL, REQUEST_ID

KEYS = [REQUEST_ID, "item_id"]

MODEL_REGISTRY = {
    "RMSE": {
        "adapter": "catboost",
        "kind": "regressor",
        "loss_function": "RMSE",
    },
    "QuerySoftMax": {
        "adapter": "catboost",
        "kind": "ranker",
        "loss_function": "QuerySoftMax",
    },
    "PairLogit:max_pairs=5000": {
        "adapter": "catboost",
        "kind": "ranker",
        "loss_function": "PairLogit:max_pairs=5000",
        "max_pairs": 5000,
    },
    "rank_xendcg": {
        "adapter": "lightgbm",
        "objective": "rank_xendcg",
    },
    "lambdarank": {
        "adapter": "lightgbm",
        "objective": "lambdarank",
    },
}


def safe_model_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "model"


def model_artifact_filename(name: str) -> str:
    spec = MODEL_REGISTRY[name]
    return "model.cbm" if spec["adapter"] == "catboost" else "model.txt"


def _plain(value):
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "items"):
        return {str(k): _plain(v) for k, v in value.items()}
    return value


def model_params(name: str, cfg) -> dict:
    spec = MODEL_REGISTRY[name]
    if spec["adapter"] == "catboost":
        params = OmegaConf.to_container(cfg.benchmark.catboost, resolve=True)
        return {
            "loss_function": str(spec["loss_function"]),
            **params,
            "verbose": False,
            "allow_writing_files": False,
        }
    params = OmegaConf.to_container(cfg.benchmark.lightgbm, resolve=True)
    return {
        "objective": str(spec["objective"]),
        **params,
        "verbosity": -1,
    }


def _group_frames(frame: pl.DataFrame, feature_names: list[str]):
    ordered = frame.sort([REQUEST_ID, "item_id"])
    X = ordered.select(feature_names).to_numpy().astype("float64")
    labels = ordered[LABEL].to_numpy().astype(np.int64)
    request_ids = ordered[REQUEST_ID].to_list()
    seen: set[str] = set()
    previous = None
    for rid in request_ids:
        if rid != previous:
            if rid in seen:
                raise ValueError("group rows must be contiguous after sorting")
            seen.add(rid)
            previous = rid
    return ordered, X, labels, request_ids


def _predict_matrix(frame: pl.DataFrame, feature_names: list[str]) -> np.ndarray:
    return frame.select(feature_names).to_numpy().astype("float64")


class CatBoostAdapter:
    def __init__(
        self,
        *,
        kind: str,
        loss_function: str,
        params: dict,
    ):
        self.kind = kind
        self.loss_function = loss_function
        self.params = params
        self.model = None

    def fit(self, frame: pl.DataFrame, feature_names: list[str]) -> "CatBoostAdapter":
        from catboost import CatBoostRanker, CatBoostRegressor, Pool

        ordered, X, labels, request_ids = _group_frames(frame, feature_names)
        ctor = CatBoostRegressor if self.kind == "regressor" else CatBoostRanker
        self.model = ctor(
            loss_function=self.loss_function,
            **{k: v for k, v in self.params.items() if k != "loss_function"},
        )
        self.model.fit(
            Pool(
                X,
                label=labels,
                group_id=request_ids if self.kind != "regressor" else None,
                feature_names=list(feature_names),
            )
        )
        return self

    def predict(self, frame: pl.DataFrame, feature_names: list[str]) -> np.ndarray:
        if self.model is None:
            raise ValueError("model is not fitted or loaded")
        X = _predict_matrix(frame, feature_names)
        return np.asarray(self.model.predict(X), dtype=np.float64)

    def save(self, path: str | Path) -> Path:
        if self.model is None:
            raise ValueError("model is not fitted")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))
        return path

    def load(self, path: str | Path) -> "CatBoostAdapter":
        from catboost import CatBoostRanker, CatBoostRegressor

        ctor = CatBoostRegressor if self.kind == "regressor" else CatBoostRanker
        self.model = ctor()
        self.model.load_model(str(path))
        return self


class LightGBMAdapter:
    def __init__(self, *, objective: str, params: dict):
        self.objective = objective
        self.params = params
        self.booster = None

    def fit(self, frame: pl.DataFrame, feature_names: list[str]) -> "LightGBMAdapter":
        import lightgbm as lgb

        ordered, X, labels, _request_ids = _group_frames(frame, feature_names)
        group_sizes = (
            ordered.group_by(REQUEST_ID, maintain_order=True).len()["len"].to_list()
        )
        if sum(group_sizes) != ordered.height:
            raise ValueError("group sizes do not sum to row count")
        model = lgb.LGBMRanker(
            objective=self.objective,
            **{k: v for k, v in self.params.items() if k != "objective"},
        )
        model.fit(X, labels, group=group_sizes)
        self.booster = model.booster_
        return self

    def predict(self, frame: pl.DataFrame, feature_names: list[str]) -> np.ndarray:
        if self.booster is None:
            raise ValueError("model is not fitted or loaded")
        X = _predict_matrix(frame, feature_names)
        num_threads = int(self.params.get("n_jobs", 2))
        return np.asarray(
            self.booster.predict(X, num_threads=num_threads), dtype=np.float64
        )

    def save(self, path: str | Path) -> Path:
        if self.booster is None:
            raise ValueError("model is not fitted")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path))
        return path

    def load(self, path: str | Path) -> "LightGBMAdapter":
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=str(path))
        return self


def make_model_adapter(name: str, cfg):
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"unknown benchmark model {name!r}; available: {sorted(MODEL_REGISTRY)}"
        )
    spec = MODEL_REGISTRY[name]
    params = model_params(name, cfg)
    if spec["adapter"] == "catboost":
        return CatBoostAdapter(
            kind=str(spec["kind"]),
            loss_function=str(spec["loss_function"]),
            params=params,
        )
    return LightGBMAdapter(objective=str(spec["objective"]), params=params)
