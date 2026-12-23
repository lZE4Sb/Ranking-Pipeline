"""Генерация и кеширование BGE-эмбеддингов (BAAI/bge-small-en-v1.5)."""

from __future__ import annotations

import ctypes
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from src.data.contracts import ITEM_ID, REQUEST_ID, validate_vectors

BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_DIM = 384
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBEDDING_CACHE_VERSION = "bge_cache_v2"


def add_query_prefix(text: str, prefix: str) -> str:
    """Добавить префикс инструкции запроса ровно один раз."""
    if not isinstance(text, str):
        raise TypeError("query text must be a string")
    if not prefix:
        return text
    if text.startswith(prefix):
        return text
    return prefix + text


def _sha256_texts(ids, texts) -> str:
    payload = json.dumps(
        list(zip(list(ids), list(texts))), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _cache_descriptor(
    role: str,
    ids,
    texts,
    params: dict,
) -> dict:
    return {
        "cache_version": EMBEDDING_CACHE_VERSION,
        "role": role,
        "ids": list(ids),
        "texts_sha256": _sha256_texts(ids, texts),
        "params": {
            "model": params["model"],
            "revision": params["revision"],
            "dim": int(params["dim"]),
            "query_prefix": "",
            "max_length": int(params["max_length"]),
            "batch_size": int(params["batch_size"]),
            "precision": str(params["precision"]),
            "device": str(params["device"]),
            "tokenization_scheme": "sentence-transformers-hf-tokenizer",
        },
    }


def compute_cache_key(
    role: str, ids, texts, params: dict
) -> tuple[str, str]:
    if role not in ("queries", "items"):
        raise ValueError(f"role must be 'queries' or 'items', got {role!r}")
    ids_list = list(ids)
    texts_list = list(texts)
    if len(ids_list) != len(texts_list):
        raise ValueError("ids and texts must have equal length")
    if len(set(ids_list)) != len(ids_list):
        raise ValueError("ids must be unique")
    pairs = sorted(zip(ids_list, texts_list))
    if any(not isinstance(i, str) or not i for i, _ in pairs):
        raise ValueError("ids must be non-empty strings")
    if any(not isinstance(t, str) for _, t in pairs):
        raise TypeError("texts must be strings")
    sorted_ids = [i for i, _ in pairs]
    sorted_texts = [t for _, t in pairs]
    descriptor = _cache_descriptor(role, sorted_ids, sorted_texts, params)
    if role == "queries":
        prefix = str(params.get("query_prefix", ""))
        input_texts = [add_query_prefix(t, prefix) for t in sorted_texts]
        descriptor["query_prefix"] = prefix
        descriptor["input_texts_sha256"] = _sha256_texts(sorted_ids, input_texts)
    key = hashlib.sha256(
        json.dumps(descriptor, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return key, descriptor["texts_sha256"]


def _cache_paths(cache_dir: Path, role: str, key: str) -> tuple[Path, Path]:
    return cache_dir / f"{role}_{key}.parquet", cache_dir / f"{role}_{key}.json"


def load_cached_vectors(
    cache_dir: str | Path,
    role: str,
    key: str,
    *,
    expected_ids,
    id_column: str,
    dim: int | None,
    texts_sha256: str | None = None,
) -> tuple[pl.DataFrame, dict] | None:
    cache_dir = Path(cache_dir)
    parquet_path, meta_path = _cache_paths(cache_dir, role, key)
    if not parquet_path.is_file() or not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("cache_key") != key or meta.get("role") != role:
        return None
    if texts_sha256 is not None and meta.get("texts_sha256") != texts_sha256:
        return None
    # Проверяем байты до использования. Одних ID и размерности недостаточно.
    checksum = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    if meta.get("cache_version") != EMBEDDING_CACHE_VERSION or meta.get("parquet_sha256") != checksum:
        raise ValueError(f"embedding cache checksum mismatch: {parquet_path}")
    frame = pl.read_parquet(parquet_path)
    missing = [c for c in (id_column, "vector") if c not in frame.columns]
    if missing:
        raise ValueError(f"cached vectors missing columns: {missing}")
    if set(frame[id_column].to_list()) != set(expected_ids):
        return None
    validate_vectors(frame, id_column=id_column, dim=dim)
    return frame.sort(id_column), meta


def _windows_preload_torch() -> None:
    if os.name != "nt":
        return
    try:
        import importlib.util

        spec = importlib.util.find_spec("torch")
        if spec is None or not spec.submodule_search_locations:
            return
        torch_dir = Path(list(spec.submodule_search_locations)[0])
        lib_dir = torch_dir / "lib"
        if lib_dir.is_dir():
            os.add_dll_directory(str(lib_dir))
            for pyd in glob.glob(str(torch_dir / "_C*.pyd")):
                ctypes.CDLL(pyd)
    except Exception:
        # Ошибка импорта проявится ниже при импорте torch/sentence_transformers.
        pass


def _make_bge_encoder(params: dict):
    _windows_preload_torch()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(params["model"]),
        revision=str(params["revision"]),
        device=str(params["device"]),
        cache_folder=str(params["model_cache_dir"]),
    )
    model.max_seq_length = int(params["max_length"])
    tokenizer = model.tokenizer
    tokenizer_info = {
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
        "model_max_length": getattr(tokenizer, "model_max_length", None),
        "max_seq_length": int(model.max_seq_length),
        "truncation": True,
        "max_length": int(params["max_length"]),
        "padding": "per batch (SentenceTransformer.encode default)",
        "normalize_embeddings": False,
        "precision": str(params["precision"]),
        "batch_size": int(params["batch_size"]),
        "device": str(params["device"]),
        "query_prefix": str(params.get("query_prefix", ""))
        if str(params["role"]) == "queries"
        else "",
    }

    def encode(input_texts: list[str]) -> np.ndarray:
        embeddings = model.encode(
            input_texts,
            batch_size=int(params["batch_size"]),
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != int(params["dim"]):
            raise ValueError(
                f"BGE embedding shape {arr.shape} does not match dim {params['dim']}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("BGE returned non-finite embeddings")
        return arr

    return encode, tokenizer_info


def get_or_encode_vectors(
    *,
    role: str,
    ids,
    texts,
    id_column: str,
    params: dict,
    cache_dir: str | Path,
    encoder=None,
    tokenizer_info: dict | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Загрузить векторы из кеша или закодировать; кеш разделён по роли и параметрам."""
    if role not in ("queries", "items"):
        raise ValueError(f"role must be 'queries' or 'items', got {role!r}")
    if str(params.get("precision")) != "fp32":
        raise ValueError("only fp32 embeddings are supported")
    t_start = time.perf_counter()
    ids_list = [str(i) for i in ids]
    texts_list = list(texts)
    key, texts_sha = compute_cache_key(role, ids_list, texts_list, params)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected_ids = ids_list
    cached = load_cached_vectors(
        cache_dir,
        role,
        key,
        expected_ids=expected_ids,
        id_column=id_column,
        dim=int(params["dim"]),
        texts_sha256=texts_sha,
    )
    if cached is not None:
        frame, meta = cached
        return frame, {
            "cache_hit": True,
            "cache_key": key,
            "cache_path": str(_cache_paths(cache_dir, role, key)[0]),
            "cache_sha256": meta["parquet_sha256"],
            "texts_sha256": texts_sha,
            "role": role,
            "params": meta.get("params"),
            "tokenization": meta.get("tokenization"),
            "model_load_sec": 0.0,
            "encode_sec": 0.0,
            "total_sec": time.perf_counter() - t_start,
        }

    pairs = sorted(zip(ids_list, texts_list))
    sorted_ids = [i for i, _ in pairs]
    sorted_texts = [t for _, t in pairs]
    prefix = str(params.get("query_prefix", "")) if role == "queries" else ""
    input_texts = [
        add_query_prefix(text, prefix) if role == "queries" else text
        for text in sorted_texts
    ]
    model_load_sec = 0.0
    if encoder is None:
        encode_params = {**params, "role": role}
        t0 = time.perf_counter()
        encode_fn, tok_info = _make_bge_encoder(encode_params)
        model_load_sec = time.perf_counter() - t0
    else:
        encode_fn = encoder
        tok_info = tokenizer_info or {
            "tokenizer_class": "injected",
            "max_length": int(params["max_length"]),
            "truncation": True,
            "precision": str(params["precision"]),
            "batch_size": int(params["batch_size"]),
            "device": str(params["device"]),
            "query_prefix": prefix,
        }
    t0 = time.perf_counter()
    vectors = np.asarray(encode_fn(input_texts), dtype=np.float32)
    encode_sec = time.perf_counter() - t0
    if vectors.shape != (len(sorted_ids), int(params["dim"])):
        raise ValueError(
            f"encoder returned shape {vectors.shape}, expected "
            f"{(len(sorted_ids), int(params['dim']))}"
        )
    if not np.isfinite(vectors).all():
        raise ValueError("encoder returned non-finite vectors")
    norms = np.linalg.norm(vectors, axis=1)
    if (norms <= 0).any() or not np.isfinite(norms).all():
        raise ValueError("encoder returned zero or non-finite norm vectors")
    frame = pl.DataFrame(
        {
            id_column: sorted_ids,
            "vector": vectors.tolist(),
        }
    )
    validate_vectors(frame, id_column=id_column, dim=int(params["dim"]))
    parquet_path, meta_path = _cache_paths(cache_dir, role, key)
    tmp_parquet = parquet_path.with_suffix(".parquet.tmp")
    tmp_meta = meta_path.with_suffix(".json.tmp")
    frame.write_parquet(tmp_parquet)
    meta = {
        "cache_version": EMBEDDING_CACHE_VERSION,
        "cache_key": key,
        "role": role,
        "texts_sha256": texts_sha,
        "params": {
            "model": params["model"],
            "revision": params["revision"],
            "dim": int(params["dim"]),
            "query_prefix": prefix,
            "max_length": int(params["max_length"]),
            "batch_size": int(params["batch_size"]),
            "precision": str(params["precision"]),
            "device": str(params["device"]),
        },
        "tokenization": tok_info,
        "n_vectors": len(sorted_ids),
        "parquet_sha256": hashlib.sha256(tmp_parquet.read_bytes()).hexdigest(),
    }
    tmp_meta.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(tmp_parquet, parquet_path)
    os.replace(tmp_meta, meta_path)
    return frame, {
        "cache_hit": False,
        "cache_key": key,
        "cache_path": str(parquet_path),
        "cache_sha256": meta["parquet_sha256"],
        "texts_sha256": texts_sha,
        "role": role,
        "params": meta["params"],
        "tokenization": tok_info,
        "model_load_sec": model_load_sec,
        "encode_sec": encode_sec,
        "total_sec": time.perf_counter() - t_start,
    }


def embedding_library_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in ("torch", "sentence-transformers", "transformers", "faiss-cpu", "tokenizers"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    _windows_preload_torch()
    try:
        import torch

        out["torch_cuda_available"] = bool(torch.cuda.is_available())
        out["torch_device_count"] = (
            int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        )
    except Exception:
        out["torch_cuda_available"] = None
        out["torch_device_count"] = None
    return out
