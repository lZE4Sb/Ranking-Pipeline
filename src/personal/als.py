"""Snapshot ALS для персональных рекомендаций RetailRocket (этап 12a)."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from src.data.contracts import ITEM_ID

EVENT_WEIGHT = {"viewed": 1.0, "addtocart": 2.0, "purchased": 3.0}
ALS_ARTIFACT_FILES = [
    "users.parquet",
    "items.parquet",
    "user_factors.npy",
    "item_factors.npy",
    "matrix.npz",
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _library_versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("implicit", "scipy", "numpy", "polars", "threadpoolctl"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def slice_checksums(slice_dir: Path) -> dict:
    meta_path = slice_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing slice metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    checks = meta.get("prepare_checksums", {})
    result = {}
    for name in ("history_events.parquet", "catalog.parquet", "requests.parquet"):
        path = slice_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing slice artifact: {path}")
        if checks.get(name) != _sha256_file(path):
            raise ValueError(f"slice artifact checksum mismatch: {name}")
        result[name] = checks[name]
    return {
        "slice_dir": str(slice_dir),
        "slice_run_id": meta.get("run_id"),
        "task": meta.get("task"),
        "split": meta.get("split"),
        "cutoff_utc": meta.get("cutoff_utc"),
        "cutoff_ms": meta.get("cutoff_ms"),
        "history_start_ms": meta.get("history_start_ms"),
        "test_used": meta.get("test_used"),
        "checksums": result,
        "metadata": meta,
    }


@dataclass
class ALSModel:
    users: pl.DataFrame
    items: pl.DataFrame
    user_ids: tuple[str, ...]
    item_ids: tuple[str, ...]
    user_to_uid: dict[str, int]
    item_to_uid: dict[str, int]
    user_factors: np.ndarray
    item_factors: np.ndarray
    matrix: object
    metadata: dict

    def row_nnz(self, user_id: str) -> int:
        uid = self.user_to_uid.get(str(user_id))
        if uid is None:
            return 0
        return int(self.matrix.indptr[uid + 1] - self.matrix.indptr[uid])


def fit_snapshot(
    slice_dir: str | Path,
    *,
    target_ms: int,
    history_start_ms: int,
    als_cfg,
) -> tuple[dict, dict]:
    """Обучить ALS на history_events.parquet; requests/judgments не читаются."""
    from scipy.sparse import csr_matrix
    from implicit.cpu.als import AlternatingLeastSquares

    slice_dir = Path(slice_dir)
    info = slice_checksums(slice_dir)
    meta = info["metadata"]
    if meta.get("task") != "personal":
        raise ValueError("ALS snapshot requires a personal slice")
    if meta.get("test_used") is not False:
        raise ValueError("slice must have test_used=false")
    if int(meta["cutoff_ms"]) != int(target_ms):
        raise ValueError("slice cutoff differs from target cutoff")
    if int(meta["history_start_ms"]) != int(history_start_ms):
        raise ValueError("slice history window differs from config")

    t_build = time.perf_counter()
    history = pl.read_parquet(
        slice_dir / "history_events.parquet",
        columns=["user_id", "item_id", "event_type", "ts"],
    )
    catalog = pl.read_parquet(slice_dir / "catalog.parquet", columns=[ITEM_ID])
    if history.height == 0:
        raise ValueError("ALS history is empty")
    if history.null_count().to_numpy().sum():
        raise ValueError("history contains nulls")
    if catalog.null_count().to_numpy().sum():
        raise ValueError("catalog contains nulls")
    if catalog[ITEM_ID].n_unique() != catalog.height:
        raise ValueError("catalog item_id must be unique")
    unknown = set(history["event_type"].unique().to_list()) - set(EVENT_WEIGHT)
    if unknown:
        raise ValueError(f"unknown history event types: {sorted(unknown)}")
    ts_min = int(history["ts"].min())
    ts_max = int(history["ts"].max())
    if ts_min < int(history_start_ms) or ts_max >= int(target_ms):
        raise ValueError("history timestamps escape [T-history, T)")
    history_items = set(history["item_id"].unique().to_list())
    catalog_items = set(catalog[ITEM_ID].to_list())
    if history_items != catalog_items:
        raise ValueError("catalog does not match items observed in history")

    user_ids = sorted(str(x) for x in history["user_id"].unique().to_list())
    item_ids = sorted(str(x) for x in history["item_id"].unique().to_list())
    user_to_uid = {u: i for i, u in enumerate(user_ids)}
    item_to_uid = {it: i for i, it in enumerate(item_ids)}
    pairs = (
        history.with_columns(
            pl.col("event_type").replace_strict(EVENT_WEIGHT).alias("w")
        )
        .group_by(["user_id", "item_id"])
        .agg(pl.col("w").sum().alias("weight_sum"))
    )
    if pairs.height == 0 or (pairs["weight_sum"] <= 0).any():
        raise ValueError("invalid history weights")
    confidence = (1.0 + 10.0 * np.log1p(
        pairs["weight_sum"].to_numpy().astype(np.float64)
    )).astype(np.float32)
    if not np.isfinite(confidence).all():
        raise ValueError("non-finite confidence values")
    rows = np.fromiter(
        (user_to_uid[str(u)] for u in pairs["user_id"].to_list()),
        dtype=np.int32,
        count=pairs.height,
    )
    cols = np.fromiter(
        (item_to_uid[str(i)] for i in pairs["item_id"].to_list()),
        dtype=np.int32,
        count=pairs.height,
    )
    matrix = csr_matrix(
        (confidence, (rows, cols)),
        shape=(len(user_ids), len(item_ids)),
        dtype=np.float32,
    )
    matrix.sort_indices()
    build_sec = time.perf_counter() - t_build

    params = {
        "factors": int(als_cfg.factors),
        "regularization": float(als_cfg.regularization),
        "alpha": float(als_cfg.alpha),
        "iterations": int(als_cfg.iterations),
        "random_state": int(als_cfg.random_state),
        "use_cg": bool(als_cfg.use_cg),
        "num_threads": int(als_cfg.num_threads),
    }
    t_fit = time.perf_counter()
    with threadpool_limits(limits=1, user_api="blas"):
        model = AlternatingLeastSquares(**params)
        model.fit(matrix, show_progress=False)
    fit_sec = time.perf_counter() - t_fit
    user_factors = np.asarray(model.user_factors, dtype=np.float32)
    item_factors = np.asarray(model.item_factors, dtype=np.float32)
    expected_u = (len(user_ids), params["factors"])
    expected_i = (len(item_ids), params["factors"])
    if user_factors.shape != expected_u or item_factors.shape != expected_i:
        raise ValueError(
            f"unexpected factor shapes {user_factors.shape}, {item_factors.shape}"
        )
    if not np.isfinite(user_factors).all() or not np.isfinite(item_factors).all():
        raise ValueError("ALS factors contain non-finite values")

    data = {
        "users": pl.DataFrame(
            {"user_id": user_ids, "uid": list(range(len(user_ids)))},
            schema={"user_id": pl.String, "uid": pl.Int64},
        ),
        "items": pl.DataFrame(
            {"item_id": item_ids, "iid": list(range(len(item_ids)))},
            schema={"item_id": pl.String, "iid": pl.Int64},
        ),
        "matrix": matrix,
        "user_factors": user_factors,
        "item_factors": item_factors,
    }
    norms_user = np.linalg.norm(user_factors.astype(np.float64), axis=1)
    norms_item = np.linalg.norm(item_factors.astype(np.float64), axis=1)
    info = {
        "task": "personal",
        "split": info["split"],
        "cutoff_utc": info["cutoff_utc"],
        "cutoff_ms": info["cutoff_ms"],
        "history_start_ms": info["history_start_ms"],
        "slice_run_id": info["slice_run_id"],
        "slice_checksums": info["checksums"],
        "users": len(user_ids),
        "items": len(item_ids),
        "nnz": int(matrix.nnz),
        "shape": [len(user_ids), len(item_ids)],
        "dictionary_fingerprint": hashlib.sha256(
            json.dumps({"users": user_ids, "items": item_ids}).encode("utf-8")
        ).hexdigest(),
        "matrix_spec": {
            "axes": "user x item",
            "event_weight": EVENT_WEIGHT,
            "confidence": "1 + 10 * log1p(sum(weights))",
            "dtype": "float32",
            "dedup": "events already deduplicated by prepare slice",
        },
        "params": params,
        "score": "exact dot product, no normalization",
        "fallback": "unknown_user or zero_user_row -> popularity",
        "factor_norms": {
            "normalization": "none",
            "user": {"min": float(norms_user.min()), "max": float(norms_user.max())},
            "item": {"min": float(norms_item.min()), "max": float(norms_item.max())},
        },
        "library_versions": _library_versions(),
        "timings": {"build_csr_sec": build_sec, "fit_sec": fit_sec},
        "test_used": False,
    }
    return data, info


def save_snapshot(data: dict, info: dict, root: Path) -> dict:
    t0 = time.perf_counter()
    als_dir = Path(root) / "als"
    als_dir.mkdir(parents=True, exist_ok=True)
    data["users"].write_parquet(als_dir / "users.parquet")
    data["items"].write_parquet(als_dir / "items.parquet")
    np.save(als_dir / "user_factors.npy", data["user_factors"])
    np.save(als_dir / "item_factors.npy", data["item_factors"])
    matrix = data["matrix"]
    np.savez(
        als_dir / "matrix.npz",
        data=matrix.data,
        indices=matrix.indices,
        indptr=matrix.indptr,
        shape=np.asarray(matrix.shape, dtype=np.int64),
    )
    meta = dict(info)
    meta["artifact_sha256"] = {
        name: _sha256_file(als_dir / name) for name in ALS_ARTIFACT_FILES
    }
    meta["artifact_sizes"] = {
        name: (als_dir / name).stat().st_size for name in ALS_ARTIFACT_FILES
    }
    meta["timings"] = {**info.get("timings", {}), "serialize_sec": time.perf_counter() - t0}
    (als_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def load_snapshot(als_dir: str | Path) -> ALSModel:
    from scipy.sparse import csr_matrix

    als_dir = Path(als_dir)
    meta_path = als_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"ALS metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    checks = meta.get("artifact_sha256", {})
    for name in ALS_ARTIFACT_FILES:
        path = als_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing ALS artifact: {path}")
        if checks.get(name) != _sha256_file(path):
            raise ValueError(f"ALS artifact checksum mismatch: {name}")
    users = pl.read_parquet(als_dir / "users.parquet")
    items = pl.read_parquet(als_dir / "items.parquet")
    if users.columns != ["user_id", "uid"] or items.columns != ["item_id", "iid"]:
        raise ValueError("unexpected ALS mapping columns")
    user_ids = tuple(str(x) for x in users["user_id"].to_list())
    item_ids = tuple(str(x) for x in items["item_id"].to_list())
    if list(user_ids) != sorted(user_ids) or list(item_ids) != sorted(item_ids):
        raise ValueError("ALS mappings must be sorted lexicographically")
    if users["uid"].to_list() != list(range(len(user_ids))):
        raise ValueError("ALS user mapping indices are not contiguous")
    if items["iid"].to_list() != list(range(len(item_ids))):
        raise ValueError("ALS item mapping indices are not contiguous")
    if hashlib.sha256(
        json.dumps({"users": list(user_ids), "items": list(item_ids)}).encode("utf-8")
    ).hexdigest() != meta.get("dictionary_fingerprint"):
        raise ValueError("ALS dictionary fingerprint mismatch")
    user_factors = np.load(als_dir / "user_factors.npy")
    item_factors = np.load(als_dir / "item_factors.npy")
    if user_factors.ndim != 2 or item_factors.ndim != 2:
        raise ValueError("ALS factors must be 2-D matrices")
    if user_factors.shape[0] != len(user_ids) or item_factors.shape[0] != len(item_ids):
        raise ValueError("ALS factor rows do not match mappings")
    if user_factors.shape[1] != item_factors.shape[1]:
        raise ValueError("ALS factor dimensions differ")
    if int(user_factors.shape[1]) != int(meta["params"]["factors"]):
        raise ValueError("ALS factor dimension differs from metadata")
    if not np.isfinite(user_factors).all() or not np.isfinite(item_factors).all():
        raise ValueError("ALS factors contain non-finite values")
    user_factors = np.asarray(user_factors, dtype=np.float32)
    item_factors = np.asarray(item_factors, dtype=np.float32)
    with np.load(als_dir / "matrix.npz") as npz:
        shape = tuple(int(x) for x in npz["shape"].tolist())
        matrix = csr_matrix(
            (npz["data"], npz["indices"], npz["indptr"]),
            shape=shape,
            dtype=np.float32,
        )
    matrix.sort_indices()
    if shape != (len(user_ids), len(item_ids)):
        raise ValueError("ALS matrix shape differs from mappings")
    if int(matrix.nnz) != int(meta["nnz"]):
        raise ValueError("ALS matrix nnz differs from metadata")
    return ALSModel(
        users=users,
        items=items,
        user_ids=user_ids,
        item_ids=item_ids,
        user_to_uid={u: i for i, u in enumerate(user_ids)},
        item_to_uid={it: i for i, it in enumerate(item_ids)},
        user_factors=user_factors,
        item_factors=item_factors,
        matrix=matrix,
        metadata=meta,
    )


def exact_topk(
    scores: np.ndarray,
    k: int,
    *,
    banned: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k: score desc, item index asc (item_id лексикографически)."""
    n = len(scores)
    if n == 0 or k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    banned = banned or set()
    valid_mask = np.ones(n, dtype=bool)
    if banned:
        banned_idx = np.fromiter(banned, dtype=np.int64, count=len(banned))
        banned_idx = banned_idx[(banned_idx >= 0) & (banned_idx < n)]
        valid_mask[banned_idx] = False
    valid = np.flatnonzero(valid_mask)
    if valid.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    kk = min(int(k), int(valid.size))
    vals = scores[valid]
    if kk == valid.size:
        candidates = valid
    else:
        threshold = np.partition(vals, vals.size - kk)[vals.size - kk]
        candidates = valid[vals >= threshold]
    order = np.lexsort((candidates, -scores[candidates]))[:kk]
    chosen = candidates[order].astype(np.int64)
    return chosen, np.asarray(scores[chosen], dtype=np.float32)


def score_batch(model: ALSModel, user_ids: list[str]) -> np.ndarray:
    """Матрица скоров батча user_ids x все items (float32 dot)."""
    rows = len(user_ids)
    n_items = len(model.item_ids)
    scores = np.zeros((rows, n_items), dtype=np.float32)
    if rows == 0 or n_items == 0:
        return scores
    known_pos = []
    known_uid = []
    for pos, user_id in enumerate(user_ids):
        uid = model.user_to_uid.get(str(user_id))
        if uid is not None and model.row_nnz(str(user_id)) > 0:
            known_pos.append(pos)
            known_uid.append(uid)
    if known_uid:
        with threadpool_limits(limits=1, user_api="blas"):
            scores[known_pos] = (
                model.user_factors[np.asarray(known_uid)] @ model.item_factors.T
            )
    return scores
