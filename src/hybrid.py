"""Этап 08: dense retrieval (BGE + FAISS), RRF и сравнение BM25/dense/RRF."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from src.benchmark.evaluation import percentile_bootstrap_paired
from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.metrics import evaluate_protocol
from src.retrieval.bm25 import build_index as build_bm25_index
from src.retrieval.bm25 import catalog_sha256, retrieve as bm25_retrieve
from src.retrieval.common import CANDIDATE_COLUMNS, validate_retrieval_candidates
from src.retrieval.dense import build_index as build_dense_index
from src.retrieval.dense import read_vector_parquet, retrieve as dense_retrieve
from src.retrieval.embeddings import (
    BGE_DIM,
    BGE_MODEL,
    BGE_QUERY_PREFIX,
    BGE_REVISION,
    embedding_library_versions,
    get_or_encode_vectors,
)
from src.retrieval.fusion import (
    FUSED_COLUMNS,
    fuse_rrf,
    rrf_top,
    truncate_candidates,
)

KEYS = [REQUEST_ID, ITEM_ID]
HYBRID_STAGES = ("generate", "retrieve", "fusion", "evaluate", "all")
TRAIN = "train"
VALIDATION = "validation"
MAIN_METHODS = ("bm25", "dense", "rrf")
TRAIN_METHODS = ("bm25", "dense", "rrf", "rrf_50_50")
PROTOCOL = "full_catalog"
MIN_BOOT = 10000
BOOT_SEED = 42


def _mode_name(debug: bool) -> str:
    return "debug" if debug else "full"


def hybrid_output_dir(cfg, debug: bool) -> Path:
    h = cfg.hybrid
    return Path(h.output_root) / _mode_name(debug) / str(h.run_id)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frame_checksum(frame: pl.DataFrame, columns: list[str]) -> str:
    ordered = frame.select(columns).sort(columns)
    buffer = io.StringIO()
    ordered.write_csv(buffer)
    return hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_new_root(root: Path) -> None:
    if root.is_symlink() or root.exists():
        raise FileExistsError(
            f"Hybrid output already exists: {root}. Choose a new run_id for all/generate."
        )


def _staging_dir(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=".staging-", dir=parent))


def _publish_updates(staging: Path, root: Path) -> None:
    entries = sorted(
        (p for p in staging.rglob("*") if p.is_file()),
        key=lambda p: (p.relative_to(staging).as_posix() == "metadata.json", p.as_posix()),
    )
    backup = Path(tempfile.mkdtemp(prefix=".rollback-", dir=root.parent))
    changed: list[Path] = []
    try:
        for src in entries:
            rel = src.relative_to(staging)
            dst = root / rel
            if dst.exists() and dst.is_file() and not dst.is_symlink():
                if dst.read_bytes() == src.read_bytes():
                    continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if (
                dst.is_symlink()
                or dst.parent.resolve() != root.resolve() / rel.parent
                or (dst.exists() and not dst.is_file())
            ):
                raise FileExistsError(f"Unexpected output path: {dst}")
            saved = backup / rel
            if dst.exists():
                saved.parent.mkdir(parents=True, exist_ok=True)
                os.replace(dst, saved)
            changed.append(rel)
            os.replace(src, dst)
    except BaseException:
        for rel in reversed(changed):
            dst = root / rel
            saved = backup / rel
            if saved.exists():
                os.replace(saved, dst)
            else:
                dst.unlink(missing_ok=True)
        shutil.rmtree(backup, ignore_errors=True)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    shutil.rmtree(backup, ignore_errors=True)
    shutil.rmtree(staging, ignore_errors=True)


def _peak_memory_bytes() -> int | None:
    try:
        if sys.platform == "win32":
            import psutil

            return int(psutil.Process().memory_info().peak_wset)
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if sys.platform == "darwin" else value * 1024
    except (ImportError, AttributeError, OSError):
        return None


def _update_peak_memory(metadata: dict) -> None:
    current = _peak_memory_bytes()
    if current is None:
        return
    previous = metadata.get("peak_memory_bytes")
    metadata["peak_memory_bytes"] = max(int(previous), current) if previous else current


def _library_versions(*, with_generation: bool = False) -> dict:
    from importlib.metadata import PackageNotFoundError, version

    names = ["numpy", "polars", "catboost", "bm25s", "faiss-cpu"]
    if with_generation:
        names += ["torch", "sentence-transformers", "transformers", "tokenizers"]
    out: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    if with_generation:
        out.update(embedding_library_versions())
    return out


def _dense_params(cfg) -> dict:
    d = cfg.dense
    return {
        "model": str(d.model),
        "revision": str(d.revision),
        "dim": int(d.dim),
        "query_prefix": str(d.query_prefix),
        "batch_size": int(d.batch_size),
        "max_length": int(d.max_length),
        "precision": str(d.precision),
        "device": str(d.device),
        "cache_dir": str(d.cache_dir),
        "model_cache_dir": str(d.model_cache_dir),
    }


def _config_snapshot(cfg) -> dict:
    d = cfg.dense
    h = cfg.hybrid
    return {
        "seed": int(cfg.general.seed),
        "debug": bool(cfg.general.debug),
        "data": {
            k: v
            for k, v in OmegaConf.to_container(cfg.data, resolve=True).items()
            if k not in {"raw_dir", "processed_dir"}
        },
        "retrieval": OmegaConf.to_container(cfg.retrieval, resolve=True),
        "metrics": OmegaConf.to_container(cfg.metrics, resolve=True),
        "dense": {
            "mode": str(d.mode),
            "model": str(d.model),
            "revision": str(d.revision),
            "dim": int(d.dim),
            "query_prefix": str(d.query_prefix),
            "batch_size": int(d.batch_size),
            "max_length": int(d.max_length),
            "precision": str(d.precision),
            "device": str(d.device),
        },
        "hybrid": {
            "input_rank_limit": int(h.input_rank_limit),
            "rrf_constant": float(h.rrf_constant),
            "rrf_top_k": int(h.rrf_top_k),
            "diagnostic_rank_limit": int(h.diagnostic_rank_limit),
            "benchmark_dir": (
                None if h.get("benchmark_dir") is None else str(h.benchmark_dir)
            ),
            "source_run_id": (
                None if h.get("source_run_id") is None else str(h.source_run_id)
            ),
        },
    }


def _prepare_inputs(cfg, prepared, root: Path) -> dict:
    t0 = time.perf_counter()
    splits = prepared.request_splits
    train_ids = sorted(
        str(x)
        for x in splits.filter(pl.col("split") == TRAIN)[REQUEST_ID].to_list()
    )
    val_ids = sorted(
        str(x)
        for x in splits.filter(pl.col("split") == VALIDATION)[
            REQUEST_ID
        ].to_list()
    )
    if not train_ids or not val_ids:
        raise ValueError("hybrid requires non-empty train and validation splits")
    if set(train_ids) & set(val_ids):
        raise ValueError("train and validation request ids overlap")
    requests_all = prepared.dataset.requests.select([REQUEST_ID, "query_text"])
    requests_train = (
        requests_all.filter(pl.col(REQUEST_ID).is_in(train_ids)).sort(REQUEST_ID)
    )
    requests_validation = (
        requests_all.filter(pl.col(REQUEST_ID).is_in(val_ids)).sort(REQUEST_ID)
    )
    if requests_train.height != len(train_ids) or requests_validation.height != len(
        val_ids
    ):
        raise ValueError("split request ids are not covered by dataset.requests")
    catalog_texts = (
        prepared.dataset.catalog.select([ITEM_ID, "title"]).sort(ITEM_ID)
    )
    if catalog_texts.height == 0:
        raise ValueError("catalog must not be empty")
    if catalog_texts[ITEM_ID].n_unique() != catalog_texts.height:
        raise ValueError("catalog.item_id must be unique")
    judgments_train = (
        prepared.judgments.filter(pl.col("split") == TRAIN)
        .select([REQUEST_ID, ITEM_ID, LABEL])
        .sort(KEYS)
    )
    judgments_validation = (
        prepared.judgments.filter(pl.col("split") == VALIDATION)
        .select([REQUEST_ID, ITEM_ID, LABEL])
        .sort(KEYS)
    )
    if set(judgments_train[REQUEST_ID].unique().to_list()) - set(train_ids):
        raise ValueError("train judgments contain non-train requests")
    if set(judgments_validation[REQUEST_ID].unique().to_list()) - set(val_ids):
        raise ValueError("validation judgments contain non-validation requests")

    files = {
        "requests_train.parquet": requests_train,
        "requests_validation.parquet": requests_validation,
        "catalog_texts.parquet": catalog_texts,
        "judgments_train.parquet": judgments_train,
        "judgments_validation.parquet": judgments_validation,
    }
    for name, frame in files.items():
        frame.write_parquet(root / name)
    checksums = {
        "requests_train_sha256": _frame_checksum(
            requests_train, [REQUEST_ID, "query_text"]
        ),
        "requests_validation_sha256": _frame_checksum(
            requests_validation, [REQUEST_ID, "query_text"]
        ),
        "catalog_texts_sha256": _frame_checksum(
            catalog_texts, [ITEM_ID, "title"]
        ),
        "judgments_train_sha256": _frame_checksum(
            judgments_train, [REQUEST_ID, ITEM_ID, LABEL]
        ),
        "judgments_validation_sha256": _frame_checksum(
            judgments_validation, [REQUEST_ID, ITEM_ID, LABEL]
        ),
    }
    return {
        "timings": {"inputs_sec": time.perf_counter() - t0},
        "checksums": checksums,
        "n_train_requests": len(train_ids),
        "n_validation_requests": len(val_ids),
        "n_catalog_items": int(catalog_texts.height),
    }


def _verify_input_checksums(root: Path, metadata: dict, names: list[str]) -> None:
    specs = {
        "requests_train.parquet": (
            [REQUEST_ID, "query_text"],
            "requests_train_sha256",
        ),
        "requests_validation.parquet": (
            [REQUEST_ID, "query_text"],
            "requests_validation_sha256",
        ),
        "catalog_texts.parquet": ([ITEM_ID, "title"], "catalog_texts_sha256"),
        "judgments_train.parquet": (
            [REQUEST_ID, ITEM_ID, LABEL],
            "judgments_train_sha256",
        ),
        "judgments_validation.parquet": (
            [REQUEST_ID, ITEM_ID, LABEL],
            "judgments_validation_sha256",
        ),
    }
    checksums = metadata.get("checksums", {})
    for name in names:
        columns, key = specs[name]
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing input file: {path}")
        frame = pl.read_parquet(path)
        expected = checksums.get(key)
        if not expected or _frame_checksum(frame, columns) != expected:
            raise ValueError(f"{name} checksum mismatch")


def _verify_vector_file(entry: dict, label: str) -> Path:
    if not entry or not entry.get("path") or not entry.get("sha256"):
        raise ValueError(f"vector provenance missing {label}")
    path = Path(entry["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{label} vector file not found: {path}")
    if _sha256_file(path) != entry["sha256"]:
        raise ValueError(f"{label} vector file checksum mismatch")
    return path


def _generate_vectors(
    cfg,
    root: Path,
    *,
    encoder=None,
    tokenizer_info: dict | None = None,
) -> dict:
    t0 = time.perf_counter()
    requests_train = pl.read_parquet(root / "requests_train.parquet")
    requests_validation = pl.read_parquet(root / "requests_validation.parquet")
    catalog_texts = pl.read_parquet(root / "catalog_texts.parquet")
    mode = str(cfg.dense.mode)
    params = _dense_params(cfg)

    if mode == "import":
        q_path = cfg.dense.get("query_vectors_path")
        i_path = cfg.dense.get("item_vectors_path")
        if not q_path or not i_path:
            raise ValueError(
                "dense.mode=import requires query_vectors_path and item_vectors_path"
            )
        query_ids = sorted(
            set(requests_train[REQUEST_ID].to_list())
            | set(requests_validation[REQUEST_ID].to_list())
        )
        item_ids_expected = sorted(catalog_texts[ITEM_ID].to_list())
        configured_dim = int(cfg.dense.dim) if int(cfg.dense.dim) > 0 else None
        _q_ids, _q_mat, q_dim = read_vector_parquet(
            q_path,
            id_column=REQUEST_ID,
            expected_ids=query_ids,
            dim=configured_dim,
        )
        _i_ids, _i_mat, i_dim = read_vector_parquet(
            i_path,
            id_column=ITEM_ID,
            expected_ids=item_ids_expected,
            dim=configured_dim,
        )
        if q_dim != i_dim or q_dim <= 0:
            raise ValueError("query and item vector dimensions must match and be positive")
        q_sha = _sha256_file(Path(q_path))
        i_sha = _sha256_file(Path(i_path))
        provenance = {
            "mode": "import",
            "query_vectors": {
                "path": str(q_path),
                "sha256": q_sha,
                "n_vectors": len(query_ids),
                "dim": q_dim,
            },
            "item_vectors": {
                "path": str(i_path),
                "sha256": i_sha,
                "n_vectors": len(item_ids_expected),
                "dim": i_dim,
            },
            "params": params,
            "generation_timings": {
                "items": {"n_texts": len(item_ids_expected), "encode_sec": 0.0},
                "queries": {"n_texts": len(query_ids), "encode_sec": 0.0},
                "generation_total_sec": time.perf_counter() - t0,
            },
            "generation_sec": time.perf_counter() - t0,
        }
        return provenance
    if mode != "generate":
        raise ValueError(f"dense.mode must be 'generate' or 'import', got {mode!r}")

    t_items = time.perf_counter()
    items_frame, items_meta = get_or_encode_vectors(
        role="items",
        ids=catalog_texts[ITEM_ID].to_list(),
        texts=catalog_texts["title"].to_list(),
        id_column=ITEM_ID,
        params=params,
        cache_dir=cfg.dense.cache_dir,
        encoder=encoder,
        tokenizer_info=tokenizer_info,
    )
    items_total = time.perf_counter() - t_items
    queries_combined = pl.concat([requests_train, requests_validation]).sort(
        REQUEST_ID
    )
    query_ids = queries_combined[REQUEST_ID].to_list()
    t_queries = time.perf_counter()
    queries_frame, queries_meta = get_or_encode_vectors(
        role="queries",
        ids=query_ids,
        texts=queries_combined["query_text"].to_list(),
        id_column=REQUEST_ID,
        params=params,
        cache_dir=cfg.dense.cache_dir,
        encoder=encoder,
        tokenizer_info=tokenizer_info,
    )
    queries_total = time.perf_counter() - t_queries

    items_dim = int(np.asarray(items_frame["vector"][0], dtype=np.float32).shape[0])
    queries_dim = int(
        np.asarray(queries_frame["vector"][0], dtype=np.float32).shape[0]
    )
    if items_dim != queries_dim or items_dim <= 0:
        raise ValueError("query and item vector dimensions must match and be positive")
    if items_dim != int(cfg.dense.dim):
        raise ValueError(
            f"vector dim {items_dim} does not match configured dim {cfg.dense.dim}"
        )
    if items_frame.height != catalog_texts.height:
        raise ValueError("item vector count does not match catalog size")
    if queries_frame.height != len(query_ids):
        raise ValueError("query vector count does not match train+validation requests")

    def _entry(meta: dict, frame: pl.DataFrame) -> dict:
        return {
            "cache_hit": bool(meta["cache_hit"]),
            "cache_key": meta["cache_key"],
            "path": meta["cache_path"],
            "sha256": meta["cache_sha256"],
            "texts_sha256": meta["texts_sha256"],
            "role": meta["role"],
            "params": meta["params"],
            "tokenization": meta["tokenization"],
            "n_vectors": int(frame.height),
            "dim": items_dim,
        }

    provenance = {
        "mode": "generate",
        "item_vectors": _entry(items_meta, items_frame),
        "query_vectors": _entry(queries_meta, queries_frame),
        "params": params,
        "generation_timings": {
            "items": {
                "n_texts": int(items_frame.height),
                "batch_size": int(cfg.dense.batch_size),
                "cache_hit": bool(items_meta["cache_hit"]),
                "model_load_sec": float(items_meta.get("model_load_sec", 0.0)),
                "encode_sec": float(items_meta.get("encode_sec", 0.0)),
                "total_sec": float(items_total),
            },
            "queries": {
                "n_texts": int(queries_frame.height),
                "batch_size": int(cfg.dense.batch_size),
                "cache_hit": bool(queries_meta["cache_hit"]),
                "model_load_sec": float(queries_meta.get("model_load_sec", 0.0)),
                "encode_sec": float(queries_meta.get("encode_sec", 0.0)),
                "total_sec": float(queries_total),
            },
            "generation_total_sec": time.perf_counter() - t0,
        },
        "generation_sec": time.perf_counter() - t0,
    }
    return provenance


def _latency_stats(samples: list[float]) -> dict:
    if not samples:
        return {"p50_sec": None, "p95_sec": None, "n_queries": 0}
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "p50_sec": float(np.percentile(arr, 50)),
        "p95_sec": float(np.percentile(arr, 95)),
        "n_queries": int(arr.size),
    }


def _retrieve_stage(cfg, root: Path) -> dict:
    metadata = _read_json(root / "metadata.json")
    _verify_input_checksums(
        root,
        metadata,
        ["requests_train.parquet", "requests_validation.parquet", "catalog_texts.parquet"],
    )
    requests_train = pl.read_parquet(root / "requests_train.parquet")
    requests_validation = pl.read_parquet(root / "requests_validation.parquet")
    catalog_texts = pl.read_parquet(root / "catalog_texts.parquet")
    prov = metadata["vectors_provenance"]
    item_path = _verify_vector_file(prov.get("item_vectors", {}), "item")
    query_path = _verify_vector_file(prov.get("query_vectors", {}), "query")
    item_vectors = pl.read_parquet(item_path)
    query_vectors = pl.read_parquet(query_path)

    timings: dict = {}
    t0 = time.perf_counter()
    bm25_index = build_bm25_index(catalog_texts, cfg.retrieval)
    timings["bm25_build_index_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    dense_index = build_dense_index(
        item_vectors, catalog_texts, dim=int(cfg.dense.dim) or None
    )
    timings["dense_build_index_sec"] = time.perf_counter() - t0

    train_ids = requests_train[REQUEST_ID].to_list()
    val_ids = requests_validation[REQUEST_ID].to_list()
    q_train = query_vectors.filter(pl.col(REQUEST_ID).is_in(train_ids))
    q_val = query_vectors.filter(pl.col(REQUEST_ID).is_in(val_ids))
    if q_train.height != len(train_ids) or q_val.height != len(val_ids):
        raise ValueError("query vectors do not cover train/validation requests")

    k = int(cfg.retrieval.k)
    t0 = time.perf_counter()
    bm25_train = bm25_retrieve(bm25_index, requests_train, k=k)
    bm25_validation = bm25_retrieve(bm25_index, requests_validation, k=k)
    timings["bm25_retrieve_sec"] = time.perf_counter() - t0

    dense_times_train: list[float] = []
    dense_times_val: list[float] = []
    t0 = time.perf_counter()
    dense_train = dense_retrieve(
        dense_index,
        q_train,
        requests_train,
        k=k,
        per_request_sec=dense_times_train,
    )
    dense_validation = dense_retrieve(
        dense_index,
        q_val,
        requests_validation,
        k=k,
        per_request_sec=dense_times_val,
    )
    timings["dense_retrieve_sec"] = time.perf_counter() - t0
    timings["dense_search_latency_train"] = _latency_stats(dense_times_train)
    timings["dense_search_latency_validation"] = _latency_stats(dense_times_val)
    timings["dense_search_latency_note"] = (
        "single-query FAISS IndexFlatIP search after 1 warmup query; "
        "batch_size is not applicable"
    )

    benchmark_dir = cfg.hybrid.get("benchmark_dir")
    bm25_match: dict
    if cfg.general.debug:
        bm25_match = {"status": "skipped_debug"}
    elif benchmark_dir:
        bdir = Path(str(benchmark_dir))
        if not bdir.is_dir():
            raise FileNotFoundError(f"benchmark_dir not found: {bdir}")
        bench_req = pl.read_parquet(bdir / "requests.parquet")
        bench_cands = pl.read_parquet(bdir / "candidates.parquet")
        if set(bench_req[REQUEST_ID].to_list()) != set(train_ids):
            raise ValueError("benchmark requests differ from hybrid train requests")
        expected = bench_cands.select(CANDIDATE_COLUMNS).sort(
            [REQUEST_ID, "source_rank"]
        )
        actual = bm25_train.select(CANDIDATE_COLUMNS).sort(
            [REQUEST_ID, "source_rank"]
        )
        if not expected.equals(actual):
            raise ValueError("BM25 train candidates differ from 07b benchmark")
        bm25_match = {
            "status": "exact_match",
            "benchmark_dir": str(benchmark_dir),
            "candidates": int(actual.height),
            "requests": int(len(train_ids)),
        }
    else:
        bm25_match = {"status": "not_configured"}

    files = {
        "bm25_train.parquet": bm25_train,
        "dense_train.parquet": dense_train,
        "bm25_validation.parquet": bm25_validation,
        "dense_validation.parquet": dense_validation,
    }
    candidate_checks = dict(metadata.get("candidate_checksums", {}))
    for name, frame in files.items():
        frame.write_parquet(root / name)
        candidate_checks[name.replace(".parquet", "_sha256")] = _frame_checksum(
            frame, CANDIDATE_COLUMNS
        )

    updated = dict(metadata)
    updated["candidate_checksums"] = candidate_checks
    updated["bm25_train_match"] = bm25_match
    updated["faiss_index"] = {
        "type": "IndexFlatIP",
        "metric": "inner_product",
        "dim": int(dense_index.dim),
        "n_items": int(len(dense_index.item_ids)),
        "faiss_import_ok": True,
    }
    updated["catalog_sha256"] = catalog_sha256(catalog_texts)
    metadata_timings = dict(metadata.get("timings", {}))
    metadata_timings.update(timings)
    updated["timings"] = metadata_timings
    updated["library_versions"] = {
        **metadata.get("library_versions", {}),
        **_library_versions(with_generation=False),
    }
    _update_peak_memory(updated)
    return updated


def _fusion_stage(cfg, root: Path) -> dict:
    metadata = _read_json(root / "metadata.json")
    _verify_input_checksums(
        root, metadata, ["requests_train.parquet", "requests_validation.parquet"]
    )
    checks = metadata.get("candidate_checksums", {})
    frames: dict[tuple[str, str], pl.DataFrame] = {}
    for slice_name in (TRAIN, VALIDATION):
        for source in ("bm25", "dense"):
            name = f"{source}_{slice_name}.parquet"
            path = root / name
            if not path.is_file():
                raise FileNotFoundError(f"missing candidate file: {path}")
            frame = pl.read_parquet(path)
            expected = checks.get(f"{source}_{slice_name}_sha256")
            if not expected or _frame_checksum(frame, CANDIDATE_COLUMNS) != expected:
                raise ValueError(f"{name} checksum mismatch")
            frames[(source, slice_name)] = frame

    t0 = time.perf_counter()
    limit = int(cfg.hybrid.rrf_top_k)
    constant = float(cfg.hybrid.rrf_constant)
    source_limit = int(cfg.hybrid.input_rank_limit)
    diag_limit = int(cfg.hybrid.diagnostic_rank_limit)
    outputs: dict[str, pl.DataFrame] = {}
    for slice_name in (TRAIN, VALIDATION):
        fused = fuse_rrf(
            frames[("bm25", slice_name)],
            frames[("dense", slice_name)],
            limit=limit,
            constant=constant,
            source_limit=source_limit,
        )
        top = rrf_top(fused, limit=limit)
        validate_retrieval_candidates(
            top,
            pl.read_parquet(root / f"requests_{slice_name}.parquet"),
            k=limit,
            catalog=None,
            source_name="rrf",
            positive_scores=False,
        )
        outputs[f"rrf_union_{slice_name}.parquet"] = fused
        outputs[f"rrf_{slice_name}.parquet"] = top
    fused50 = fuse_rrf(
        truncate_candidates(frames[("bm25", TRAIN)], diag_limit),
        truncate_candidates(frames[("dense", TRAIN)], diag_limit),
        limit=limit,
        constant=constant,
        source_limit=source_limit,
    )
    top50 = rrf_top(fused50, limit=limit)
    validate_retrieval_candidates(
        top50,
        pl.read_parquet(root / "requests_train.parquet"),
        k=limit,
        catalog=None,
        source_name="rrf",
        positive_scores=False,
    )
    outputs["rrf_50_50_union_train.parquet"] = fused50
    outputs["rrf_50_50_train.parquet"] = top50

    fusion_sec = time.perf_counter() - t0
    fusion_checks = dict(metadata.get("fusion_checksums", {}))
    for name, frame in outputs.items():
        if frame.select([REQUEST_ID, ITEM_ID]).n_unique() != frame.height:
            raise ValueError(f"{name}: duplicate (request_id, item_id) pairs")
        frame.write_parquet(root / name)
        fusion_checks[name.replace(".parquet", "_sha256")] = _frame_checksum(
            frame, FUSED_COLUMNS
        )

    updated = dict(metadata)
    updated["fusion_checksums"] = fusion_checks
    timings = dict(metadata.get("timings", {}))
    timings["fusion_sec"] = fusion_sec
    updated["timings"] = timings
    _update_peak_memory(updated)
    return updated


def _eval_records(ids: list[str], judgments: pl.DataFrame, predictions: dict, cfg, slice_name: str):
    records: list[dict] = []
    frames: list[pl.DataFrame] = []
    metric_names = list(cfg.metrics.protocols[PROTOCOL])
    if not metric_names:
        raise ValueError("metrics.protocols.full_catalog must not be empty")
    min_label = int(cfg.metrics.min_label)
    for k in [int(x) for x in cfg.metrics.ks]:
        for method, preds in predictions.items():
            result = evaluate_protocol(
                PROTOCOL,
                ids,
                preds,
                judgments,
                k=k,
                min_label=min_label,
                metrics=metric_names,
            )
            for metric_res in result.values():
                records.append(
                    {
                        "slice": slice_name,
                        "protocol": PROTOCOL,
                        "method": method,
                        "metric": metric_res.metric,
                        "k": metric_res.k,
                        "min_label": metric_res.min_label,
                        "value": metric_res.value,
                        "n_total": metric_res.n_total,
                        "n_scored": metric_res.n_scored,
                        "exclusions": metric_res.exclusions,
                        "diagnostics": metric_res.diagnostics,
                    }
                )
                frames.append(
                    metric_res.per_request.select([REQUEST_ID, "value", "status"])
                    .with_columns(
                        pl.lit(slice_name).alias("slice"),
                        pl.lit(PROTOCOL).alias("protocol"),
                        pl.lit(method).alias("method"),
                        pl.lit(metric_res.metric).alias("metric"),
                        pl.lit(metric_res.k).cast(pl.Int64).alias("k"),
                        pl.lit(metric_res.min_label).cast(pl.Int64).alias("min_label"),
                    )
                )
    return records, pl.concat(frames, how="vertical")


def _records_table(records: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "slice": r["slice"],
                "protocol": r["protocol"],
                "method": r["method"],
                "metric": r["metric"],
                "k": r["k"],
                "min_label": r["min_label"],
                "value": r["value"],
                "n_total": r["n_total"],
                "n_scored": r["n_scored"],
                "exclusions_json": json.dumps(r["exclusions"], ensure_ascii=False),
                "diagnostics_json": json.dumps(r["diagnostics"], ensure_ascii=False),
            }
            for r in records
        ]
    )


def _candidate_map(frame: pl.DataFrame, ids: list[str]) -> dict[str, dict[str, tuple[int, float]]]:
    groups: dict[str, dict[str, tuple[int, float]]] = {rid: {} for rid in ids}
    if frame.height:
        for rid, iid, rank, score in frame.select(
            [REQUEST_ID, ITEM_ID, "source_rank", "source_score"]
        ).iter_rows():
            if rid in groups:
                groups[rid][iid] = (int(rank), float(score))
    return groups


def _exact_diagnostics(judgments: pl.DataFrame, groups: dict) -> dict:
    exact: dict[str, set[str]] = defaultdict(set)
    for rid, iid in judgments.filter(pl.col(LABEL) == 2).select(
        [REQUEST_ID, ITEM_ID]
    ).iter_rows():
        exact[rid].add(iid)
    ids = sorted(exact)
    hits = {q: set(groups.get(q, {})) & exact[q] for q in ids}
    at100 = {
        q: {iid for iid, (rank, _) in groups.get(q, {}).items() if rank <= 100} & exact[q]
        for q in ids
    }
    at10 = {
        q: {
            iid
            for iid, (rank, _score) in sorted(
                groups.get(q, {}).items(), key=lambda item: (item[1][0], item[0])
            )[:10]
        }
        & exact[q]
        for q in ids
    }
    return {
        "candidates": int(sum(len(group) for group in groups.values())),
        "empty_outputs": int(sum(not group for group in groups.values())),
        "exact_queries": len(ids),
        "exact_pairs_found": int(sum(len(hits[q]) for q in ids)),
        "zero_hit_queries": int(sum(not hits[q] for q in ids)),
        "all_exact_found_queries": int(sum(hits[q] == exact[q] for q in ids)),
        "recall_10": fmean(len(at10[q]) / len(exact[q]) for q in ids) if ids else None,
        "recall_100": fmean(len(at100[q]) / len(exact[q]) for q in ids) if ids else None,
        "oracle_recall_10": (
            fmean(min(10, len(hits[q])) / len(exact[q]) for q in ids)
            if ids
            else None
        ),
    }


def _exact_hits(judgments: pl.DataFrame, groups: dict) -> dict[str, set[str]]:
    exact: dict[str, set[str]] = defaultdict(set)
    for rid, iid in judgments.filter(pl.col(LABEL) == 2).select(
        [REQUEST_ID, ITEM_ID]
    ).iter_rows():
        exact[rid].add(iid)
    return {q: set(groups.get(q, {})) & exact[q] for q in sorted(exact)}


def _complementarity(judgments: pl.DataFrame, maps: dict[str, dict]) -> dict:
    hits = {method: _exact_hits(judgments, groups) for method, groups in maps.items()}
    bm = hits["bm25"]
    dn = hits["dense"]
    rr = hits["rrf"]
    r5 = hits["rrf_50_50"]
    keys = sorted(bm)

    def _gained(method: str) -> int:
        return sum(len(hits[method][q] - bm[q]) for q in keys)

    def _lost(method: str) -> int:
        return sum(len(bm[q] - hits[method][q]) for q in keys)

    def _rescued(method: str) -> int:
        return sum(not bm[q] and bool(hits[method][q]) for q in keys)

    def _lost_queries(method: str) -> int:
        return sum(bool(bm[q]) and not hits[method][q] for q in keys)

    return {
        "bm25_only_exact": sum(len(bm[q] - dn[q]) for q in keys),
        "dense_only_exact": sum(len(dn[q] - bm[q]) for q in keys),
        "shared_exact": sum(len(bm[q] & dn[q]) for q in keys),
        "rrf_gained_exact_vs_bm25": _gained("rrf"),
        "rrf_lost_exact_vs_bm25": _lost("rrf"),
        "rrf_50_50_gained_exact_vs_bm25": _gained("rrf_50_50"),
        "rrf_50_50_lost_exact_vs_bm25": _lost("rrf_50_50"),
        "dense_rescued_queries": _rescued("dense"),
        "rrf_rescued_queries": _rescued("rrf"),
        "rrf_lost_queries": _lost_queries("rrf"),
        "rrf_50_50_rescued_queries": _rescued("rrf_50_50"),
        "rrf_50_50_lost_queries": _lost_queries("rrf_50_50"),
        "bm25_zero_hit_queries": sum(not bm[q] for q in keys),
        "dense_zero_hit_queries": sum(not dn[q] for q in keys),
        "rrf_zero_hit_queries": sum(not rr[q] for q in keys),
        "rrf_50_50_zero_hit_queries": sum(not r5[q] for q in keys),
    }


def _output_diagnostics(ids: list[str], frames: dict[str, pl.DataFrame]) -> dict:
    n = len(ids)
    result = {}
    for method, frame in frames.items():
        counts = frame.group_by(REQUEST_ID).len() if frame.height else None
        count_map = (
            dict(counts.select([REQUEST_ID, "len"]).iter_rows())
            if counts is not None and counts.height
            else {}
        )
        sizes = [int(count_map.get(rid, 0)) for rid in ids]
        present = sum(1 for rid in ids if count_map.get(rid, 0) > 0)
        result[method] = {
            "n_requests": n,
            "requests_with_output": present,
            "empty_outputs": n - present,
            "empty_output_share": (n - present) / n if n else None,
            "candidates": int(frame.height),
            "min_per_request": min(sizes) if sizes else None,
            "max_per_request": max(sizes) if sizes else None,
            "mean_per_request": fmean(sizes) if sizes else None,
        }
    return result


def _union_size_diagnostics(frame: pl.DataFrame, label: str) -> dict:
    if frame.height == 0:
        return {
            "label": label,
            "rows": 0,
            "requests": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
        }
    sizes = frame.group_by(REQUEST_ID).len()["len"].to_list()
    return {
        "label": label,
        "rows": int(frame.height),
        "requests": len(sizes),
        "min": int(min(sizes)),
        "max": int(max(sizes)),
        "mean": float(fmean(sizes)),
        "median": float(median(sizes)),
    }


def _bootstrap_comparisons(
    per_request: pl.DataFrame,
    methods: tuple[str, ...],
    *,
    slice_name: str,
) -> list[dict]:
    comparisons: list[dict] = []
    metric_keys = sorted(
        {
            (row["metric"], int(row["k"]))
            for row in per_request.select(["metric", "k"]).unique().to_dicts()
        }
    )
    for method in methods:
        if method == "bm25":
            continue
        for metric, k in metric_keys:
            a = per_request.filter(
                (pl.col("method") == method)
                & (pl.col("metric") == metric)
                & (pl.col("k") == k)
            )
            b = per_request.filter(
                (pl.col("method") == "bm25")
                & (pl.col("metric") == metric)
                & (pl.col("k") == k)
            )
            stats = percentile_bootstrap_paired(
                a, b, n_boot=MIN_BOOT, seed=BOOT_SEED
            )
            comparisons.append(
                {
                    "slice": slice_name,
                    "method": method,
                    "reference": "bm25",
                    "metric": metric,
                    "k": int(k),
                    **stats,
                }
            )
    return comparisons


def _evaluate_stage(cfg, root: Path) -> dict:
    t_start = time.perf_counter()
    metadata = _read_json(root / "metadata.json")
    _verify_input_checksums(
        root,
        metadata,
        [
            "requests_train.parquet",
            "requests_validation.parquet",
            "catalog_texts.parquet",
            "judgments_train.parquet",
            "judgments_validation.parquet",
        ],
    )
    checks = metadata.get("candidate_checksums", {})
    fusion_checks = metadata.get("fusion_checksums", {})

    def load_candidates(name: str, key: str) -> pl.DataFrame:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing candidate file: {path}")
        frame = pl.read_parquet(path)
        expected = checks.get(key)
        if not expected or _frame_checksum(frame, CANDIDATE_COLUMNS) != expected:
            raise ValueError(f"{name} checksum mismatch")
        return frame

    def load_fusion(name: str, key: str) -> pl.DataFrame:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing fusion file: {path}")
        frame = pl.read_parquet(path)
        expected = fusion_checks.get(key)
        if not expected or _frame_checksum(frame, FUSED_COLUMNS) != expected:
            raise ValueError(f"{name} checksum mismatch")
        return frame

    train_frames = {
        "bm25": load_candidates("bm25_train.parquet", "bm25_train_sha256"),
        "dense": load_candidates("dense_train.parquet", "dense_train_sha256"),
        "rrf": load_fusion("rrf_train.parquet", "rrf_train_sha256"),
        "rrf_50_50": load_fusion(
            "rrf_50_50_train.parquet", "rrf_50_50_train_sha256"
        ),
    }
    val_frames = {
        "bm25": load_candidates(
            "bm25_validation.parquet", "bm25_validation_sha256"
        ),
        "dense": load_candidates(
            "dense_validation.parquet", "dense_validation_sha256"
        ),
        "rrf": load_fusion("rrf_validation.parquet", "rrf_validation_sha256"),
    }
    union_train = load_fusion(
        "rrf_union_train.parquet", "rrf_union_train_sha256"
    )
    load_fusion("rrf_union_validation.parquet", "rrf_union_validation_sha256")
    union50_train = load_fusion(
        "rrf_50_50_union_train.parquet", "rrf_50_50_union_train_sha256"
    )

    requests_train = pl.read_parquet(root / "requests_train.parquet")
    requests_validation = pl.read_parquet(root / "requests_validation.parquet")
    judgments_train = pl.read_parquet(root / "judgments_train.parquet")
    judgments_validation = pl.read_parquet(root / "judgments_validation.parquet")
    train_ids = sorted(requests_train[REQUEST_ID].to_list())
    val_ids = sorted(requests_validation[REQUEST_ID].to_list())
    if len(train_ids) != metadata.get("n_train_requests"):
        raise ValueError("train request count mismatch")
    if len(val_ids) != metadata.get("n_validation_requests"):
        raise ValueError("validation request count mismatch")

    def to_predictions(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.select(
            [REQUEST_ID, ITEM_ID, pl.col("source_score").alias("score")]
        )

    train_preds = {m: to_predictions(f) for m, f in train_frames.items()}
    val_preds = {m: to_predictions(f) for m, f in val_frames.items()}

    train_records, train_per_request = _eval_records(
        train_ids, judgments_train, train_preds, cfg, TRAIN
    )
    val_records, val_per_request = _eval_records(
        val_ids, judgments_validation, val_preds, cfg, VALIDATION
    )

    train_maps = {
        m: _candidate_map(f, train_ids) for m, f in train_frames.items()
    }
    val_maps = {m: _candidate_map(f, val_ids) for m, f in val_frames.items()}
    exact_stats = {
        m: _exact_diagnostics(judgments_train, groups)
        for m, groups in train_maps.items()
    }
    complementarity = _complementarity(judgments_train, train_maps)
    output_diag_train = _output_diagnostics(train_ids, train_frames)
    output_diag_val = _output_diagnostics(val_ids, val_frames)
    sizes_diag = {
        "rrf_union_train": _union_size_diagnostics(
            union_train, "rrf_union_train"
        ),
        "rrf_50_50_union_train": _union_size_diagnostics(
            union50_train, "rrf_50_50_union_train"
        ),
        "max_input_pairs_per_request": 2 * int(cfg.hybrid.input_rank_limit),
        "rrf_output_top_k": int(cfg.hybrid.rrf_top_k),
        "rrf_50_50_max_input_pairs_per_request": 2
        * int(cfg.hybrid.diagnostic_rank_limit),
    }
    train_bootstrap = _bootstrap_comparisons(
        train_per_request, TRAIN_METHODS, slice_name=TRAIN
    )
    val_bootstrap = _bootstrap_comparisons(
        val_per_request, MAIN_METHODS, slice_name=VALIDATION
    )

    train_meta = {
        "run_id": metadata.get("run_id"),
        "split_id": metadata.get("split_id"),
        "debug": metadata.get("debug"),
        "slice": TRAIN,
        "protocol": PROTOCOL,
        "methods": list(TRAIN_METHODS),
        "previously_used": False,
        "test_used": False,
        "note": (
            "Recall/MRR считаются по известным Exact (неполная разметка каталога); "
            "отсутствие оценки не считается отрицательным ответом; "
            "сравнение judged_pool по обрезанным выдачам не проводится; "
            "неразмеченные пары остаются неизвестными"
        ),
    }
    val_meta = {
        "run_id": metadata.get("run_id"),
        "split_id": metadata.get("split_id"),
        "debug": metadata.get("debug"),
        "slice": VALIDATION,
        "protocol": PROTOCOL,
        "methods": list(MAIN_METHODS),
        "previously_used": True,
        "test_used": False,
        "note": (
            "validation ранее использовался для анализа; не смешивать с train; "
            "test закрыт"
        ),
    }

    train_summary = {
        "metadata": train_meta,
        "records": train_records,
        "output_diagnostics": output_diag_train,
        "exact_diagnostics": exact_stats,
        "complementarity": complementarity,
        "candidate_sizes": sizes_diag,
    }
    _write_json(root / "train_summary.json", train_summary)
    _write_json(
        root / "train_bootstrap.json",
        {"metadata": train_meta, "comparisons": train_bootstrap},
    )
    _records_table(train_records).write_parquet(root / "train_table.parquet")
    train_per_request.write_parquet(root / "train_per_request.parquet")

    vdir = root / "validation"
    vdir.mkdir(parents=True, exist_ok=True)
    val_summary = {
        "metadata": val_meta,
        "records": val_records,
        "output_diagnostics": output_diag_val,
    }
    _write_json(vdir / "validation_summary.json", val_summary)
    _write_json(
        vdir / "validation_bootstrap.json",
        {"metadata": val_meta, "comparisons": val_bootstrap},
    )
    _records_table(val_records).write_parquet(vdir / "validation_table.parquet")
    val_per_request.write_parquet(vdir / "validation_per_request.parquet")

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
    updated = dict(metadata)
    updated["evaluation"] = {
        "protocol": PROTOCOL,
        "methods_train": list(TRAIN_METHODS),
        "methods_validation": list(MAIN_METHODS),
        "validation_previously_used": True,
        "report_sha256": {name: _sha256_file(root / name) for name in report_files},
    }
    updated["evaluation"]["library_versions"] = _library_versions(with_generation=False)
    timings = dict(metadata.get("timings", {}))
    timings["evaluate_sec"] = time.perf_counter() - t_start
    updated["timings"] = timings
    _update_peak_memory(updated)
    return updated


def _with_evaluation_records(result: dict, root: Path) -> dict:
    summary_path = root / "train_summary.json"
    val_path = root / "validation" / "validation_summary.json"
    if summary_path.is_file():
        result["train_records"] = _read_json(summary_path)["records"]
    if val_path.is_file():
        result["validation_records"] = _read_json(val_path)["records"]
    return result


def run_hybrid(
    cfg,
    prepared=None,
    *,
    stage: str = "all",
    output_dir: str | Path | None = None,
    encoder=None,
    tokenizer_info: dict | None = None,
) -> dict:
    if stage not in HYBRID_STAGES:
        raise ValueError(f"hybrid stage must be one of {HYBRID_STAGES}")
    from main import _check_prepared_consistency, _validate_hybrid

    _validate_hybrid(cfg)
    debug = bool(cfg.general.debug)
    root = (
        Path(output_dir)
        if output_dir is not None
        else hybrid_output_dir(cfg, debug)
    )

    if stage in ("generate", "all"):
        if prepared is None:
            raise ValueError(f"hybrid stage {stage} requires prepared dataset")
        _require_new_root(root)
        _check_prepared_consistency(cfg, prepared)
        staging = _staging_dir(root.parent)
        try:
            t0 = time.perf_counter()
            info = _prepare_inputs(cfg, prepared, staging)
            t_gen = time.perf_counter()
            vectors = _generate_vectors(
                cfg,
                staging,
                encoder=encoder,
                tokenizer_info=tokenizer_info,
            )
            vectors["generation_sec"] = time.perf_counter() - t_gen
            metadata = {
                "run_id": str(cfg.hybrid.run_id),
                "debug": debug,
                "format_version": 1,
                "adapter": prepared.adapter,
                "task": prepared.task,
                "split_id": prepared.split_id,
                "source_mode": prepared.source_mode,
                "raw_fingerprint": prepared.raw_fingerprint,
                "source_run_id": (
                    None
                    if cfg.hybrid.get("source_run_id") is None
                    else str(cfg.hybrid.source_run_id)
                ),
                "test_used": False,
                "test_requests_encoded": 0,
                "hybrid_config": _config_snapshot(cfg),
                "n_train_requests": info["n_train_requests"],
                "n_validation_requests": info["n_validation_requests"],
                "n_catalog_items": info["n_catalog_items"],
                "checksums": info["checksums"],
                "vectors_provenance": vectors,
                "dense": _dense_params(cfg),
                "timings": {
                    **info["timings"],
                    "generate_sec": time.perf_counter() - t_gen,
                    "generation": vectors["generation_timings"],
                },
                "library_versions": _library_versions(
                    with_generation=(vectors["mode"] == "generate")
                ),
                "peak_memory_bytes": _peak_memory_bytes(),
            }
            if vectors["mode"] == "generate":
                metadata["generation_backend"] = {
                    "mode": "generate",
                    "model": str(cfg.dense.model),
                    "revision": str(cfg.dense.revision),
                    "device": str(cfg.dense.device),
                    "batch_size": int(cfg.dense.batch_size),
                    "precision": str(cfg.dense.precision),
                    "max_length": int(cfg.dense.max_length),
                    "query_prefix": str(cfg.dense.query_prefix),
                }
            else:
                metadata["generation_backend"] = {
                    "mode": "import",
                    "torch_used": False,
                }
            OmegaConf.save(cfg, staging / "config.yaml")
            _write_json(staging / "metadata.json", metadata)
            if stage == "all":
                metadata = _retrieve_stage(cfg, staging)
                _write_json(staging / "metadata.json", metadata)
                metadata = _fusion_stage(cfg, staging)
                _write_json(staging / "metadata.json", metadata)
                metadata = _evaluate_stage(cfg, staging)
                metadata = dict(metadata)
                metadata["timings"]["all_total_sec"] = time.perf_counter() - t0
                _update_peak_memory(metadata)
                _write_json(staging / "metadata.json", metadata)
            _require_new_root(root)
            staging.rename(root)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        result = {"output_dir": root, "metadata": metadata, "stage": stage}
        if stage == "all":
            _with_evaluation_records(result, root)
        return result

    if not (root / "metadata.json").exists():
        raise FileNotFoundError(
            f"Нет metadata.json в {root}; сначала выполните generate или all"
        )
    metadata = _read_json(root / "metadata.json")
    if metadata.get("run_id") != cfg.hybrid.run_id:
        raise ValueError("hybrid run_id differs from saved run")
    if metadata.get("hybrid_config") != _config_snapshot(cfg):
        raise ValueError(
            "hybrid config differs from saved run; use a new run_id for all/generate"
        )
    staging = _staging_dir(root.parent)
    try:
        shutil.copytree(root, staging, dirs_exist_ok=True)
        t0 = time.perf_counter()
        if stage == "retrieve":
            updated = _retrieve_stage(cfg, staging)
            updated["timings"]["retrieve_stage_sec"] = time.perf_counter() - t0
        elif stage == "fusion":
            updated = _fusion_stage(cfg, staging)
            updated["timings"]["fusion_stage_sec"] = time.perf_counter() - t0
        elif stage == "evaluate":
            updated = _evaluate_stage(cfg, staging)
            updated["timings"]["evaluate_stage_sec"] = time.perf_counter() - t0
        else:
            raise ValueError(f"unsupported incremental stage {stage!r}")
        # При изменении предыдущего шага оставшиеся в каталоге отчёты устареют.
        for key in ("candidate_checksums", "fusion_checksums"):
            if key in metadata and updated.get(key) != metadata[key]:
                raise ValueError(f"{key} changed on replay. Use a new run_id.")
        _write_json(staging / "metadata.json", updated)
        _publish_updates(staging, root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    result = {"output_dir": root, "metadata": updated, "stage": stage}
    if stage == "evaluate":
        _with_evaluation_records(result, root)
    return result


__all__ = [
    "BGE_DIM",
    "BGE_MODEL",
    "BGE_QUERY_PREFIX",
    "BGE_REVISION",
    "HYBRID_STAGES",
    "hybrid_output_dir",
    "run_hybrid",
]
