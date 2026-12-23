"""Замороженный Cross-Encoder и кеш сырых логитов для rerank-эксперимента 09.

Torch/Transformers импортируются лениво: старые профили и evaluate/rerank
по сохранённым логитам не требуют загрузки модели и сети.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from src.retrieval.embeddings import _windows_preload_torch

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CE_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
CE_WEIGHTS_SHA256 = (
    "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
)
CE_MAX_LENGTH = 128
CE_CACHE_VERSION = "ce_cache_v2"
CE_ENTRY_FIELDS = ["split", "request_id", "item_id", "query_text", "title", "phase"]
CE_SCORE_COLUMNS = [
    "split",
    "request_id",
    "item_id",
    "query_text",
    "title",
    "pair_key",
    "logit",
]
CE_PAIR_COLUMNS = [
    "split",
    "request_id",
    "item_id",
    "query_text",
    "title",
    "pair_key",
    "ce_logit",
]


def text_pair_key(query_text: str, title: str) -> str:
    if not isinstance(query_text, str) or not isinstance(title, str):
        raise TypeError("query_text and title must be strings")
    payload = json.dumps(
        [query_text, title], ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _payload_checksum(frame: pl.DataFrame) -> str:
    ordered = frame.select(CE_SCORE_COLUMNS).sort(CE_SCORE_COLUMNS)
    buffer = ordered.write_csv()
    return hashlib.sha256(buffer.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_entries(entries) -> list[dict]:
    by_key: dict[tuple[str, str, str], dict] = {}
    for raw in entries:
        missing = [field for field in CE_ENTRY_FIELDS if field not in raw]
        if missing:
            raise ValueError(f"CE entry missing fields {missing}")
        split, rid, iid = str(raw["split"]), str(raw["request_id"]), str(raw["item_id"])
        q, t, phase = str(raw["query_text"]), str(raw["title"]), str(raw["phase"])
        if phase not in ("full_catalog", "judged_pool_extra"):
            raise ValueError(f"unexpected phase {phase!r}")
        key = (split, rid, iid)
        if key in by_key:
            old = by_key[key]
            if (old["query_text"], old["title"]) != (q, t):
                raise ValueError(f"conflicting texts for CE entry {key}")
            continue
        by_key[key] = {
            "split": split,
            "request_id": rid,
            "item_id": iid,
            "query_text": q,
            "title": t,
            "phase": phase,
        }
    return [by_key[key] for key in sorted(by_key)]


def _backend_identity(scorer, local_model: str | None) -> dict:
    if scorer is not None:
        # Кеш подставного скорера не должен использоваться штатной моделью.
        identity = getattr(scorer, "cache_identity", None)
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError("An injected scorer must declare a stable cache_identity")
        return {"kind": "injected", "identity": identity}
    if not local_model:
        return {"kind": "hub"}
    path = Path(local_model)
    weights = path / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"local_model weights not found: {weights}")
    if _sha256_file(weights) != CE_WEIGHTS_SHA256:
        raise ValueError("local_model weights SHA-256 mismatch")
    files = {
        f.name: _sha256_file(f) for f in sorted(path.iterdir())
        if f.is_file() and f.suffix in {".json", ".txt", ".model"}
    }
    return {"kind": "local", "weights": CE_WEIGHTS_SHA256, "files": files}


def ce_cache_descriptor(
    entries,
    *,
    model: str,
    revision: str,
    max_length: int,
    batch_size: int,
    device: str,
    precision: str = "fp32",
    backend: dict | None = None,
) -> tuple[str, dict, list[dict], str]:
    canonical = _canonical_entries(entries)
    workload = [
        [
            entry["split"],
            entry["request_id"],
            entry["item_id"],
            entry["query_text"],
            entry["title"],
            entry["phase"],
        ]
        for entry in canonical
    ]
    workload_sha = hashlib.sha256(
        json.dumps(workload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    descriptor = {
        "backend": backend if backend is not None else {"kind": "hub"},
        "cache_version": CE_CACHE_VERSION,
        "model": str(model),
        "revision": str(revision),
        "workload_sha256": workload_sha,
        "n_pairs": len(canonical),
        "tokenization": {
            "input": "query_text+title",
            "prefix": None,
            "padding": "per_batch",
            "truncation": True,
            "max_length": int(max_length),
            "return_tensors": "pt",
        },
        "compute": {
            "precision": str(precision),
            "eval": True,
            "inference_mode": True,
            "device": str(device),
            "batch_size": int(batch_size),
            "model_class": "AutoModelForSequenceClassification",
            "logit": "raw_first_logit",
            "scoring_order": (
                "phase full_catalog then judged_pool_extra; within phase split "
                "train then validation; within group by "
                "(len(query_text)+len(title), request_id, item_id)"
            ),
        },
    }
    key = hashlib.sha256(
        json.dumps(descriptor, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return key, descriptor, canonical, workload_sha


def _cache_paths(cache_dir: Path, key: str) -> tuple[Path, Path]:
    return cache_dir / f"ce_{key}.parquet", cache_dir / f"ce_{key}.json"


def load_ce_cache(
    cache_dir: str | Path,
    key: str,
    descriptor: dict,
    canonical_entries: list[dict],
) -> tuple[dict[tuple[str, str, str], float], dict] | None:
    cache_dir = Path(cache_dir)
    parquet_path, meta_path = _cache_paths(cache_dir, key)
    if not parquet_path.is_file() and not meta_path.is_file():
        return None
    if not parquet_path.is_file() or not meta_path.is_file():
        raise ValueError(f"incomplete CE cache entry: {parquet_path.name}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("cache_key") != key or meta.get("cache_version") != CE_CACHE_VERSION:
        raise ValueError(f"CE cache metadata mismatch: {meta_path}")
    if meta.get("descriptor") != descriptor:
        raise ValueError(f"CE cache descriptor mismatch: {meta_path}")
    parquet_sha = _sha256_file(parquet_path)
    if meta.get("parquet_sha256") != parquet_sha:
        raise ValueError(f"CE cache checksum mismatch: {parquet_path}")
    frame = pl.read_parquet(parquet_path)
    missing = [c for c in CE_SCORE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"CE cache missing columns {missing}")
    if frame.height != len(canonical_entries):
        raise ValueError("CE cache pair count mismatch")
    if frame["logit"].null_count() > 0:
        raise ValueError("CE cache contains null logits")
    if frame.select(["split", "request_id", "item_id"]).n_unique() != frame.height:
        raise ValueError("CE cache contains duplicate pair keys")
    if meta.get("payload_sha256") != _payload_checksum(frame):
        raise ValueError(f"CE cache payload checksum mismatch: {parquet_path}")
    expected = {
        (entry["split"], entry["request_id"], entry["item_id"]): entry
        for entry in canonical_entries
    }
    by_key: dict[tuple[str, str, str], float] = {}
    for row in frame.select(CE_SCORE_COLUMNS).iter_rows(named=True):
        key3 = (row["split"], row["request_id"], row["item_id"])
        entry = expected.get(key3)
        if entry is None:
            raise ValueError(f"CE cache has unexpected key {key3}")
        if (
            row["query_text"] != entry["query_text"]
            or row["title"] != entry["title"]
            or row["pair_key"] != text_pair_key(entry["query_text"], entry["title"])
        ):
            raise ValueError(f"CE cache text mismatch for pair {key3}")
        value = float(row["logit"])
        if not math.isfinite(value):
            raise ValueError("CE cache contains non-finite logits")
        by_key[key3] = value
    if set(by_key) != set(expected):
        raise ValueError("CE cache does not cover expected pairs")
    return by_key, meta


def save_ce_cache(
    cache_dir: str | Path,
    key: str,
    descriptor: dict,
    canonical_entries: list[dict],
    logits: dict[tuple[str, str, str], float],
    *,
    tokenization: dict,
    environment: dict,
    model_info: dict,
) -> dict:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in canonical_entries:
        key3 = (entry["split"], entry["request_id"], entry["item_id"])
        if key3 not in logits:
            raise ValueError(f"missing logit for CE pair {key3}")
        value = float(logits[key3])
        if not math.isfinite(value):
            raise ValueError(f"non-finite logit for CE pair {key3}")
        rows.append(
            {
                "split": entry["split"],
                "request_id": entry["request_id"],
                "item_id": entry["item_id"],
                "query_text": entry["query_text"],
                "title": entry["title"],
                "pair_key": text_pair_key(entry["query_text"], entry["title"]),
                "logit": value,
            }
        )
    frame = pl.DataFrame(
        rows,
        schema={
            "split": pl.String,
            "request_id": pl.String,
            "item_id": pl.String,
            "query_text": pl.String,
            "title": pl.String,
            "pair_key": pl.String,
            "logit": pl.Float64,
        },
        orient="row",
    ).sort(["split", "request_id", "item_id"])
    parquet_path, meta_path = _cache_paths(cache_dir, key)
    tmp_parquet = parquet_path.with_suffix(".parquet.tmp")
    tmp_meta = meta_path.with_suffix(".json.tmp")
    frame.write_parquet(tmp_parquet)
    parquet_sha = _sha256_file(tmp_parquet)
    meta = {
        "cache_version": CE_CACHE_VERSION,
        "cache_key": key,
        "descriptor": descriptor,
        "workload_sha256": descriptor["workload_sha256"],
        "n_pairs": len(canonical_entries),
        "logit_dtype": "float32->float64",
        "parquet_sha256": parquet_sha,
        "payload_sha256": _payload_checksum(frame),
        "tokenization": tokenization,
        "environment": environment,
        "model_info": model_info,
    }
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_parquet, parquet_path)
    os.replace(tmp_meta, meta_path)
    return {
        "cache_hit": False,
        "cache_key": key,
        "cache_path": str(parquet_path),
        "cache_parquet_sha256": parquet_sha,
        "cache_payload_sha256": meta["payload_sha256"],
        "n_pairs": len(canonical_entries),
        "n_unique_text_pairs": len(
            {(entry["query_text"], entry["title"]) for entry in canonical_entries}
        ),
        "tokenization": tokenization,
        "environment": environment,
        "model_info": model_info,
    }


@dataclass
class FrozenCrossEncoder:
    tokenizer: object
    model: object
    torch: object
    device: str
    max_length: int
    batch_size: int
    model_name: str
    revision: str
    local_model: str | None
    tokenization: dict
    environment: dict
    model_info: dict

    def score_pairs(
        self, pairs: list[tuple[str, str]]
    ) -> tuple[np.ndarray, dict]:
        if not pairs:
            return np.empty((0,), dtype=np.float32), {
                "n_pairs": 0,
                "n_batches": 0,
                "tokenization_sec": 0.0,
                "inference_sec": 0.0,
            }
        torch = self.torch
        device = self.device
        cuda = device.startswith("cuda")
        if cuda:
            torch.cuda.synchronize()
        chunks = []
        tokenize_sec = 0.0
        inference_sec = 0.0
        n_batches = 0
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            t0 = time.perf_counter()
            enc = self.tokenizer(
                [q for q, _ in batch],
                [t for _, t in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            if device != "cpu":
                enc = {k: v.to(device) for k, v in enc.items()}
            if cuda:
                torch.cuda.synchronize()
            tokenize_sec += time.perf_counter() - t0
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self.model(**enc).logits
            if cuda:
                torch.cuda.synchronize()
            inference_sec += time.perf_counter() - t0
            if tuple(out.shape) != (len(batch), 1):
                raise ValueError(f"Invalid CE logits shape {tuple(out.shape)}")
            values = out[:, 0].detach().cpu().numpy().astype(np.float32)
            if not np.isfinite(values).all():
                raise ValueError("CE returned non-finite logits")
            chunks.append(values)
            n_batches += 1
        if cuda:
            torch.cuda.synchronize()
        return np.concatenate(chunks), {
            "n_pairs": len(pairs),
            "n_batches": n_batches,
            "tokenization_sec": tokenize_sec,
            "inference_sec": inference_sec,
        }

    def vram_peak_bytes(self) -> int | None:
        if not self.device.startswith("cuda"):
            return None
        return int(self.torch.cuda.max_memory_allocated())


def load_cross_encoder(
    *,
    model: str,
    revision: str,
    device: str,
    max_length: int,
    batch_size: int,
    model_cache_dir: str | None = None,
    local_model: str | None = None,
) -> FrozenCrossEncoder:
    _windows_preload_torch()
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    if local_model:
        local_path = Path(local_model)
        if not local_path.is_dir():
            raise FileNotFoundError(f"local_model directory not found: {local_path}")
        weights = local_path / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"local_model weights not found: {weights}")
        if _sha256_file(weights) != CE_WEIGHTS_SHA256:
            raise ValueError("local_model weights SHA-256 mismatch")
        name = str(local_path)
        load_kwargs = {"local_files_only": True}
    else:
        name = model
        load_kwargs = {"revision": revision}
        if model_cache_dir:
            load_kwargs["cache_dir"] = str(model_cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(name, **load_kwargs)
    model_obj = AutoModelForSequenceClassification.from_pretrained(
        name, **load_kwargs
    ).float().eval()
    model_obj.to(device)
    tokenizer_info = {
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
        "model_max_length": getattr(tokenizer, "model_max_length", None),
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "max_length": int(max_length),
        "truncation": True,
        "padding": "per_batch",
        "return_tensors": "pt",
        "precision": "fp32",
        "input": "query_text,title",
        "prefix": None,
    }
    cuda_available = bool(torch.cuda.is_available())
    device_name = (
        torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    )
    environment = {
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "transformers": transformers.__version__,
        "cuda_available": cuda_available,
        "cuda_device_count": int(torch.cuda.device_count()) if cuda_available else 0,
        "requested_device": device,
        "device_name": device_name,
        "platform": platform.platform(),
    }
    model_info = {
        "model": model,
        "revision": revision,
        "local_model": local_model,
        "model_class": type(model_obj).__name__,
        "num_labels": int(model_obj.config.num_labels),
        "weights_sha256_expected": CE_WEIGHTS_SHA256,
    }
    return FrozenCrossEncoder(
        tokenizer=tokenizer,
        model=model_obj,
        torch=torch,
        device=device,
        max_length=int(max_length),
        batch_size=int(batch_size),
        model_name=model,
        revision=revision,
        local_model=local_model,
        tokenization=tokenizer_info,
        environment=environment,
        model_info=model_info,
    )


def _scoring_groups(entries: list[dict]) -> list[list[dict]]:
    groups: dict[tuple[int, str], list[dict]] = {}
    phase_order = {"full_catalog": 0, "judged_pool_extra": 1}
    split_order = {"train": 0, "validation": 1}
    for entry in entries:
        key = (phase_order[entry["phase"]], entry["split"])
        groups.setdefault(key, []).append(entry)
    ordered_groups = []
    for key in sorted(groups, key=lambda item: (item[0], split_order.get(item[1], 9), item[1])):
        group = sorted(
            groups[key],
            key=lambda entry: (
                len(entry["query_text"]) + len(entry["title"]),
                entry["request_id"],
                entry["item_id"],
            ),
        )
        ordered_groups.append(group)
    return ordered_groups


def score_entries(
    entries,
    *,
    model: str,
    revision: str,
    device: str,
    max_length: int,
    batch_size: int,
    cache_dir: str | Path,
    model_cache_dir: str | None = None,
    local_model: str | None = None,
    precision: str = "fp32",
    scorer=None,
) -> tuple[dict[tuple[str, str, str], float], dict, object | None]:
    """Вернуть logits по (split, request_id, item_id), используя кеш или модель."""
    key, descriptor, canonical, workload_sha = ce_cache_descriptor(
        entries,
        model=model,
        revision=revision,
        max_length=max_length,
        batch_size=batch_size,
        device=device,
        precision=precision,
        backend=_backend_identity(scorer, local_model),
    )
    cached = load_ce_cache(cache_dir, key, descriptor, canonical)
    if cached is not None:
        logits, meta = cached
        parquet_path, _ = _cache_paths(Path(cache_dir), key)
        info = {
            "cache_hit": True,
            "cache_key": key,
            "cache_path": str(parquet_path),
            "cache_parquet_sha256": meta["parquet_sha256"],
            "cache_payload_sha256": meta["payload_sha256"],
            "n_pairs": len(canonical),
            "n_unique_text_pairs": len(
                {(entry["query_text"], entry["title"]) for entry in canonical}
            ),
            "workload_sha256": workload_sha,
            "descriptor": descriptor,
            "tokenization": meta.get("tokenization"),
            "environment": meta.get("environment"),
            "model_info": meta.get("model_info"),
            "timings": {
                "model_load_sec": 0.0,
                "tokenization_sec": 0.0,
                "inference_sec": 0.0,
                "n_batches": 0,
                "total_sec": 0.0,
                "model_loaded": False,
            },
        }
        return logits, info, None

    model_load_sec = 0.0
    if scorer is None:
        t0 = time.perf_counter()
        scorer = load_cross_encoder(
            model=model,
            revision=revision,
            device=device,
            max_length=max_length,
            batch_size=batch_size,
            model_cache_dir=model_cache_dir,
            local_model=local_model,
        )
        model_load_sec = time.perf_counter() - t0
    t_start = time.perf_counter()
    logits: dict[tuple[str, str, str], float] = {}
    tokenization_sec = 0.0
    inference_sec = 0.0
    n_batches = 0
    for group in _scoring_groups(canonical):
        pair_texts = [(entry["query_text"], entry["title"]) for entry in group]
        arr, group_timings = scorer.score_pairs(pair_texts)
        values = np.asarray(arr, dtype=np.float32)
        if values.shape != (len(group),):
            raise ValueError(f"Invalid CE output shape {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("CE returned non-finite logits")
        tokenization_sec += float(group_timings.get("tokenization_sec", 0.0))
        inference_sec += float(group_timings.get("inference_sec", 0.0))
        n_batches += int(group_timings.get("n_batches", 0))
        for entry, value in zip(group, values.tolist()):
            logits[(entry["split"], entry["request_id"], entry["item_id"])] = float(value)
    if set(logits) != {
        (entry["split"], entry["request_id"], entry["item_id"])
        for entry in canonical
    }:
        raise ValueError("CE score result does not cover all entries")
    env = getattr(scorer, "environment", None) or {}
    tokenization = getattr(scorer, "tokenization", None) or {
        "max_length": int(max_length),
        "truncation": True,
        "padding": "per_batch",
        "precision": str(precision),
        "input": "query_text,title",
        "prefix": None,
    }
    model_info = getattr(scorer, "model_info", None) or {
        "model": str(model),
        "revision": str(revision),
        "local_model": local_model,
    }
    saved = save_ce_cache(
        cache_dir,
        key,
        descriptor,
        canonical,
        logits,
        tokenization=tokenization,
        environment=env,
        model_info=model_info,
    )
    timings = {
        "model_load_sec": float(model_load_sec),
        "tokenization_sec": float(tokenization_sec),
        "inference_sec": float(inference_sec),
        "n_batches": int(n_batches),
        "total_sec": float(time.perf_counter() - t_start + model_load_sec),
        "model_loaded": True,
    }
    info = {
        **saved,
        "workload_sha256": workload_sha,
        "descriptor": descriptor,
        "timings": timings,
    }
    return logits, info, scorer
