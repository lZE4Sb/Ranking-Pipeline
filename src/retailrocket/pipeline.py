"""Оркестрация временного RetailRocket пайплайна (стадии prepare/retrieve/
evaluate/sample/all) для задач A (personal) и C (item)."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import polars as pl
from omegaconf import OmegaConf

from src.data.contracts import ITEM_ID, REQUEST_ID
from src.hybrid import (
    _peak_memory_bytes,
    _publish_updates,
    _read_json,
    _require_new_root,
    _sha256_file,
    _staging_dir,
    _update_peak_memory,
    _write_json,
)
from src.policies.policy import parse_restrictions  # noqa: F401 (единый контекст)
from src.retailrocket.evaluation import (
    add_goal_diagnostics,
    evaluate_source,
)
from src.retailrocket.prepare import (
    REQUEST_COLUMNS,
    prepare_windows,
    task_parameters,
)
from src.retailrocket.sample import build_training_pairs
from src.retailrocket.sources import (
    CANDIDATE_COLUMNS,
    CANDIDATE_SCHEMA,
    _combine_parts,
    build_index,
    generate_chunk,
)

RR_STAGES = ("prepare", "retrieve", "evaluate", "sample", "all")
PREPARE_FILES = [
    "history_events.parquet",
    "catalog.parquet",
    "requests.parquet",
    "judgments.parquet",
    "diagnostics.json",
]


def _mode_name(debug: bool) -> str:
    return "debug" if debug else "full"


def retailrocket_output_dir(cfg, debug: bool) -> Path:
    r = cfg.retailrocket
    return Path(r.output_root) / str(r.task) / _mode_name(debug) / str(r.run_id)


def _snapshot(cfg) -> dict:
    r = OmegaConf.to_container(cfg.retailrocket, resolve=True)
    r = dict(r)
    r.pop("run_id", None)
    r.pop("output_root", None)
    r.pop("source_run_id", None)
    return {
        "seed": int(cfg.general.seed),
        "debug": bool(cfg.general.debug),
        "retailrocket": r,
    }


def _library_versions() -> dict:
    out = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for name in ("numpy", "polars"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _code_version() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def _artifact_checksums(root: Path, names) -> dict:
    checks = {}
    for name in names:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing artifact: {path}")
        checks[name] = _sha256_file(path)
    return checks


def _verify_checks(metadata: dict, root: Path, key: str, names=None) -> None:
    stored = metadata.get(key, {})
    items = stored if names is None else {n: stored.get(n) for n in names}
    for name, expected in items.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing artifact: {path}")
        if not expected or _sha256_file(path) != expected:
            raise ValueError(f"{name} checksum mismatch")


def _prepare_stage(cfg, root: Path, metadata: dict) -> dict:
    t0 = time.perf_counter()
    prepared = prepare_windows(cfg, root)
    _write_json(root / "diagnostics.json", prepared["diagnostics"])
    checks = _artifact_checksums(root, PREPARE_FILES)
    metadata = dict(metadata)
    metadata.update(
        {
            "task": prepared["task"],
            "split": prepared["split"],
            "cutoff_utc": prepared["cutoff_utc"],
            "cutoff_ms": prepared["cutoff_ms"],
            "history_start_ms": prepared["history_start_ms"],
            "horizon_end_ms": prepared["horizon_end_ms"],
            "parameters": prepared["parameters"],
            "task_parameters": prepared["task_parameters"],
            "data_identity": prepared["data_identity"],
            "events_meta": prepared["events_meta"],
            "counts": prepared["counts"],
            "diagnostics": prepared["diagnostics"],
            "debug_info": prepared["debug_info"],
            "availability_enabled": False,
            "prepare_checksums": checks,
            "artifact_checksums": {**metadata.get("artifact_checksums", {}), **checks},
        }
    )
    timings = dict(metadata.get("timings", {}))
    timings["prepare_sec"] = time.perf_counter() - t0
    metadata["timings"] = timings
    _update_peak_memory(metadata)
    return metadata


def _protocol_for(task: str, source: str) -> str:
    return "novel" if task == "personal" and source == "novel_only_pop" else "main"


def _validate_chunk_candidates(
    frame: pl.DataFrame,
    *,
    task: str,
    chunk_requests: pl.DataFrame,
    catalog_ids: set[str],
    sources: list[str],
    list_size: int,
) -> None:
    if frame.height == 0:
        return
    missing = [c for c in CANDIDATE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"candidates missing columns {missing}")
    if frame.null_count().to_numpy().sum():
        raise ValueError("candidates contain nulls")
    chunk_ids = set(chunk_requests[REQUEST_ID].to_list())
    if set(frame[REQUEST_ID].to_list()) - chunk_ids:
        raise ValueError("candidates contain foreign request_id")
    if set(frame["source"].to_list()) - set(sources):
        raise ValueError("candidates contain unexpected source")
    for source in sources:
        expected_protocol = _protocol_for(task, source)
        subset_proto = frame.filter(pl.col("source") == source)["protocol"].unique().to_list()
        if any(p != expected_protocol for p in subset_proto):
            raise ValueError(f"unexpected protocol for {source}")
    if not frame[ITEM_ID].is_in(list(catalog_ids)).all():
        raise ValueError("candidates contain item outside catalog")
    if frame.select([REQUEST_ID, "source", ITEM_ID]).n_unique() != frame.height:
        raise ValueError("candidates contain duplicate request/source/item")
    grouped = frame.group_by([REQUEST_ID, "source"]).agg(
        pl.len().alias("n"),
        pl.col("final_rank").min().alias("min_rank"),
        pl.col("final_rank").max().alias("max_rank"),
        pl.col("final_rank").n_unique().alias("uniq_rank"),
        pl.col(ITEM_ID).n_unique().alias("uniq_item"),
    )
    if grouped.height:
        bad = grouped.filter(
            (pl.col("n") > list_size)
            | (pl.col("min_rank") != 1)
            | (pl.col("max_rank") != pl.col("n"))
            | (pl.col("uniq_rank") != pl.col("n"))
            | (pl.col("uniq_item") != pl.col("n"))
        )
        if bad.height:
            raise ValueError(f"invalid candidate ranks/budget: {bad.head(1).to_dicts()}")
    if task == "item":
        anchors = chunk_requests.select([REQUEST_ID, "anchor_item_id"])
        check = frame.select([REQUEST_ID, ITEM_ID]).join(
            anchors, on=REQUEST_ID, how="inner"
        )
        if check.filter(pl.col(ITEM_ID) == pl.col("anchor_item_id")).height:
            raise ValueError("anchor item leaked into candidates")


def _retrieve_stage(cfg, root: Path, metadata: dict) -> dict:
    t0 = time.perf_counter()
    if metadata.get("retailrocket_config") != _snapshot(cfg):
        raise ValueError("retailrocket config differs from saved run")
    # Retrieve не читает judgments: только requests/catalog/history.
    _verify_checks(
        metadata,
        root,
        "prepare_checksums",
        ["history_events.parquet", "catalog.parquet", "requests.parquet"],
    )
    params = task_parameters(cfg)
    params["list_size"] = int(cfg.retailrocket.list_size)
    params["chunk_size"] = int(cfg.retailrocket.chunk_size)
    requests = pl.read_parquet(root / "requests.parquet").select(REQUEST_COLUMNS)
    catalog = pl.read_parquet(root / "catalog.parquet")
    history = pl.read_parquet(root / "history_events.parquet")
    catalog_ids = set(catalog[ITEM_ID].to_list())
    sources = [str(s) for s in cfg.retailrocket.sources]
    if requests.height:
        requests = requests.sort(REQUEST_ID)
    t_index = time.perf_counter()
    index = build_index(history, requests, params)
    index_build_sec = time.perf_counter() - t_index
    parts_dir = root / ".candidate_parts"
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True)
    parts = []
    rows_total = 0
    t_chunks = time.perf_counter()
    chunk_size = int(cfg.retailrocket.chunk_size)
    for idx, start in enumerate(range(0, requests.height, chunk_size)):
        chunk = requests.slice(start, chunk_size)
        frame = generate_chunk(
            chunk,
            index,
            sources=sources,
            list_size=int(cfg.retailrocket.list_size),
        )
        if frame.height:
            frame = frame.select(CANDIDATE_COLUMNS)
        _validate_chunk_candidates(
            frame,
            task=params["task"],
            chunk_requests=chunk,
            catalog_ids=catalog_ids,
            sources=sources,
            list_size=int(cfg.retailrocket.list_size),
        )
        part = parts_dir / f"part_{idx:05d}.parquet"
        frame.write_parquet(part)
        parts.append(part)
        rows_total += frame.height
    candidates_path = root / "candidates.parquet"
    _combine_parts(parts, candidates_path)
    shutil.rmtree(parts_dir, ignore_errors=True)
    chunks_sec = time.perf_counter() - t_chunks
    cand_sha = _sha256_file(candidates_path)
    retrieval_diag = {
        "sources": sources,
        "candidate_rows": int(rows_total),
        "chunk_size": int(chunk_size),
        "chunks": int(len(parts)),
    }
    if params["task"] == "personal":
        retrieval_diag["pop_items"] = len(index["pop_items"])
        retrieval_diag["cold_start_unknown_user_falls_back_to_pop"] = True
    else:
        retrieval_diag.update(index.get("retrieval_diagnostics", {}))
        retrieval_diag["pop_items"] = len(index["pop_items"])
    metadata = dict(metadata)
    metadata["retrieve_checksums"] = {"candidates.parquet": cand_sha}
    metadata["artifact_checksums"] = {
        **metadata.get("artifact_checksums", {}),
        "candidates.parquet": cand_sha,
    }
    metadata["retrieval"] = {
        "sources": sources,
        "candidate_rows": int(rows_total),
        "diagnostics": retrieval_diag,
        "timings": {
            "index_build_sec": index_build_sec,
            "chunk_retrieve_sec": chunks_sec,
            "chunk_size": int(chunk_size),
            "chunks": int(len(parts)),
        },
    }
    timings = dict(metadata.get("timings", {}))
    timings["retrieve_sec"] = time.perf_counter() - t0
    timings["index_build_sec"] = index_build_sec
    timings["chunk_retrieve_sec"] = chunks_sec
    metadata["timings"] = timings
    _update_peak_memory(metadata)
    return metadata


def _evaluate_stage(cfg, root: Path, metadata: dict) -> dict:
    t0 = time.perf_counter()
    if metadata.get("retailrocket_config") != _snapshot(cfg):
        raise ValueError("retailrocket config differs from saved run")
    _verify_checks(metadata, root, "prepare_checksums", PREPARE_FILES)
    _verify_checks(metadata, root, "artifact_checksums", ["candidates.parquet"])
    _verify_checks(metadata, root, "retrieve_checksums", ["candidates.parquet"])
    params = task_parameters(cfg)
    task = params["task"]
    sources = [str(s) for s in cfg.retailrocket.sources]
    ks = [int(k) for k in cfg.retailrocket.metrics.ks]
    min_label = int(cfg.retailrocket.metrics.min_label)
    list_size = int(cfg.retailrocket.list_size)
    chunk_size = int(cfg.retailrocket.chunk_size)
    requests = pl.read_parquet(root / "requests.parquet").select(REQUEST_COLUMNS)
    judgments = pl.read_parquet(root / "judgments.parquet")
    catalog = pl.read_parquet(root / "catalog.parquet")
    catalog_ids = set(catalog[ITEM_ID].to_list())
    ids = sorted(str(x) for x in requests[REQUEST_ID].to_list())
    candidate_path = root / "candidates.parquet"
    source_metrics = {}
    per_frames = []
    for source in sources:
        protocol = _protocol_for(task, source)
        cand = (
            pl.scan_parquet(candidate_path)
            .filter(pl.col("source") == source)
            .collect()
        )
        if cand.height:
            if set(cand[REQUEST_ID].to_list()) - set(ids):
                raise ValueError(f"{source}: unknown request ids")
            if not cand[ITEM_ID].is_in(list(catalog_ids)).all():
                raise ValueError(f"{source}: item outside catalog")
            if cand.select([REQUEST_ID, ITEM_ID]).n_unique() != cand.height:
                raise ValueError(f"{source}: duplicate request/item")
            grouped = cand.group_by(REQUEST_ID).agg(
                pl.len().alias("n"),
                pl.col("final_rank").min().alias("lo"),
                pl.col("final_rank").max().alias("hi"),
                pl.col("final_rank").n_unique().alias("ur"),
                pl.col(ITEM_ID).n_unique().alias("ui"),
            )
            if grouped.filter(
                (pl.col("n") > list_size)
                | (pl.col("lo") != 1)
                | (pl.col("hi") != pl.col("n"))
                | (pl.col("ur") != pl.col("n"))
                | (pl.col("ui") != pl.col("n"))
            ).height:
                raise ValueError(f"{source}: invalid ranks or budget")
            if task == "item":
                anchors = requests.select([REQUEST_ID, "anchor_item_id"])
                if cand.select([REQUEST_ID, ITEM_ID]).join(
                    anchors, on=REQUEST_ID, how="inner"
                ).filter(pl.col(ITEM_ID) == pl.col("anchor_item_id")).height:
                    raise ValueError(f"{source}: anchor leaked")
        else:
            cand = pl.DataFrame(schema=CANDIDATE_SCHEMA)
        if task == "personal" and source == "novel_only_pop":
            goals = judgments.filter(pl.col("is_novel")).select(
                [REQUEST_ID, ITEM_ID, "label"]
            )
        else:
            goals = judgments.select([REQUEST_ID, ITEM_ID, "label"])
        metrics, per_request = evaluate_source(
            ids,
            cand,
            goals,
            len(catalog_ids),
            task=task,
            source=source,
            protocol=protocol,
            ks=ks,
            min_label=min_label,
            list_size=list_size,
            chunk_size=chunk_size,
        )
        add_goal_diagnostics(
            metrics,
            candidates=cand,
            goals=goals,
            catalog_ids=catalog_ids,
        )
        metrics["protocol"] = protocol
        source_metrics[source] = metrics
        per_frames.append(per_request)
    per_request_all = (
        pl.concat(per_frames, how="vertical")
        if per_frames
        else pl.DataFrame()
    )
    per_request_all.write_parquet(root / "per_request.parquet")
    _write_json(root / "metrics.json", {"sources": source_metrics})
    diag = json.loads(json.dumps(metadata.get("diagnostics", {}), ensure_ascii=False))
    task_key = "personal" if task == "personal" else "item"
    diag_section = dict(diag.get(task_key, {}))
    if task == "item":
        diag_section["no_neighbors"] = metadata.get("retrieval", {}).get(
            "diagnostics", {}
        ).get("no_neighbors")
    for source in sources:
        diag_section[source] = source_metrics[source]
    overall = {
        "task": task,
        "split": params["split"],
        "cutoff_utc": params["cutoff_utc"],
        "cutoff_ms": params["cutoff_ms"],
        "history_start_ms": params["history_start_ms"],
        "horizon_end_ms": params["horizon_end_ms"],
        "events_sha256": metadata.get("data_identity", {}).get("sha256"),
        "test_used": False,
        "previously_used": params["split"] == "validation",
        "train_only": params["split"] == "train",
        "history_unique_events": diag.get("history_unique_events"),
        "catalog": diag.get("catalog"),
        "users_28d": diag.get("users_28d"),
        "distinct_viewed_items": diag.get("distinct_viewed_items"),
        "availability_enabled": False,
        task_key: diag_section,
        "sources": source_metrics,
        "retrieval": metadata.get("retrieval"),
        "data_identity": metadata.get("data_identity"),
        "invariants": {
            "test_used": False,
            "no_duplicates": True,
            "candidate_budget_ok": True,
            "candidates_in_catalog": True,
            "anchor_excluded": True if task == "item" else None,
            "judgments_not_read_by_retrieve": True,
            "availability_disabled": True,
        },
    }
    _write_json(root / "summary.json", overall)
    _write_json(root / "metrics.json", {"sources": source_metrics})
    report_files = ["metrics.json", "summary.json", "per_request.parquet"]
    metadata = dict(metadata)
    metadata["evaluation"] = {
        "sources": source_metrics,
        "report_sha256": {name: _sha256_file(root / name) for name in report_files},
        "test_used": False,
        "previously_used": params["split"] == "validation",
        "library_versions": _library_versions(),
    }
    timings = dict(metadata.get("timings", {}))
    timings["evaluate_sec"] = time.perf_counter() - t0
    metadata["timings"] = timings
    _update_peak_memory(metadata)
    return metadata


def _sample_stage(cfg, root: Path, metadata: dict) -> dict:
    t0 = time.perf_counter()
    if cfg.retailrocket.split != "train" or metadata.get("split") != "train":
        raise ValueError("sample is allowed only for train split")
    if metadata.get("retailrocket_config") != _snapshot(cfg):
        raise ValueError("retailrocket config differs from saved run")
    _verify_checks(metadata, root, "prepare_checksums", PREPARE_FILES)
    _verify_checks(metadata, root, "artifact_checksums", ["candidates.parquet"])
    _verify_checks(metadata, root, "retrieve_checksums", ["candidates.parquet"])
    params = task_parameters(cfg)
    task = params["task"]
    sample_cfg = cfg.retailrocket.sample
    if not bool(sample_cfg.get("enabled", False)):
        raise ValueError("sample.enabled is false")
    source = str(sample_cfg.source)
    if source not in [str(s) for s in cfg.retailrocket.sources]:
        raise ValueError("sample.source must be in retailrocket.sources")
    requests = pl.read_parquet(root / "requests.parquet").select(REQUEST_COLUMNS)
    judgments = pl.read_parquet(root / "judgments.parquet")
    candidates = (
        pl.scan_parquet(root / "candidates.parquet")
        .filter(pl.col("source") == source)
        .select([REQUEST_ID, ITEM_ID, "source", "final_rank", "source_score", "origin", "backfilled"])
        .collect()
    )
    pairs, stats, diagnostics = build_training_pairs(
        requests,
        judgments,
        candidates,
        task=task,
        split="train",
        source=source,
        random_negatives=int(sample_cfg.random_negatives),
        rank_negatives=int(sample_cfg.rank_negatives),
        seed=int(cfg.general.seed if sample_cfg.get("seed") is None else sample_cfg.seed),
        chunk_size=int(cfg.retailrocket.chunk_size),
    )
    pairs.write_parquet(root / "training_pairs.parquet")
    stats.write_parquet(root / "sample_stats.parquet")
    _write_json(root / "sample_diagnostics.json", diagnostics)
    checks = _artifact_checksums(
        root, ["training_pairs.parquet", "sample_stats.parquet", "sample_diagnostics.json"]
    )
    metadata = dict(metadata)
    metadata["sample"] = {
        "diagnostics": diagnostics,
        "artifact_checksums": checks,
    }
    metadata["artifact_checksums"] = {
        **metadata.get("artifact_checksums", {}),
        **checks,
    }
    timings = dict(metadata.get("timings", {}))
    timings["sample_sec"] = time.perf_counter() - t0
    metadata["timings"] = timings
    _update_peak_memory(metadata)
    return metadata


def run_retailrocket(cfg, *, stage: str = "all", output_dir: str | Path | None = None) -> dict:
    if stage not in RR_STAGES:
        raise ValueError(f"retailrocket stage must be one of {RR_STAGES}")
    from main import _validate_retailrocket

    _validate_retailrocket(cfg)
    debug = bool(cfg.general.debug)
    root = (
        Path(output_dir)
        if output_dir is not None
        else retailrocket_output_dir(cfg, debug)
    )
    if stage in ("prepare", "all"):
        _require_new_root(root)
        staging = _staging_dir(root.parent)
        try:
            t_all = time.perf_counter()
            OmegaConf.save(cfg, staging / "config.yaml")
            metadata = {
                "run_id": str(cfg.retailrocket.run_id),
                "debug": debug,
                "format_version": 1,
                "code_version": _code_version(),
                "source_run_id": (
                    None
                    if cfg.retailrocket.get("source_run_id") is None
                    else str(cfg.retailrocket.source_run_id)
                ),
                "retailrocket_config": _snapshot(cfg),
                "test_used": False,
                "timings": {},
                "artifact_checksums": {},
            }
            metadata = _prepare_stage(cfg, staging, metadata)
            _write_json(staging / "metadata.json", metadata)
            if stage == "all":
                metadata = _retrieve_stage(cfg, staging, metadata)
                _write_json(staging / "metadata.json", metadata)
                metadata = _evaluate_stage(cfg, staging, metadata)
                _write_json(staging / "metadata.json", metadata)
                if metadata.get("split") == "train" and bool(
                    cfg.retailrocket.sample.get("enabled", False)
                ):
                    metadata = _sample_stage(cfg, staging, metadata)
                else:
                    metadata = dict(metadata)
                    metadata["sample_skipped"] = "validation split or sample disabled"
                metadata["timings"]["all_total_sec"] = time.perf_counter() - t_all
                _update_peak_memory(metadata)
                _write_json(staging / "metadata.json", metadata)
            _require_new_root(root)
            staging.rename(root)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return {
            "output_dir": root,
            "metadata": metadata,
            "stage": stage,
            "summary": metadata.get("evaluation", {}).get("sources"),
        }

    if not (root / "metadata.json").exists():
        raise FileNotFoundError(
            f"Нет metadata.json в {root}; сначала выполните prepare или all"
        )
    metadata = _read_json(root / "metadata.json")
    if metadata.get("run_id") != str(cfg.retailrocket.run_id):
        raise ValueError("retailrocket run_id differs from saved run")
    if metadata.get("retailrocket_config") != _snapshot(cfg):
        raise ValueError(
            "retailrocket config differs from saved run; use a new run_id for prepare/all"
        )
    params = task_parameters(cfg)
    for name in ("split", "task", "cutoff_ms", "cutoff_utc", "history_start_ms", "horizon_end_ms"):
        if metadata.get(name) != params[name]:
            raise ValueError(f"saved {name} differs from retailrocket config")
    if metadata.get("test_used") is not False:
        raise ValueError("source must have test_used=false")
    staging = _staging_dir(root.parent)
    try:
        shutil.copytree(root, staging, dirs_exist_ok=True)
        t0 = time.perf_counter()
        if stage == "retrieve":
            updated = _retrieve_stage(cfg, staging, metadata)
            updated["timings"]["retrieve_stage_sec"] = time.perf_counter() - t0
        elif stage == "evaluate":
            updated = _evaluate_stage(cfg, staging, metadata)
            updated["timings"]["evaluate_stage_sec"] = time.perf_counter() - t0
        elif stage == "sample":
            updated = _sample_stage(cfg, staging, metadata)
            updated["timings"]["sample_stage_sec"] = time.perf_counter() - t0
        else:
            raise ValueError(f"unsupported incremental stage {stage!r}")
        if updated.get("prepare_checksums") != metadata.get("prepare_checksums"):
            raise ValueError("prepare checksums changed on replay; use a new run_id")
        if stage in ("evaluate", "sample"):
            old_cand = metadata.get("retrieve_checksums", {}).get("candidates.parquet")
            new_cand = updated.get("retrieve_checksums", {}).get("candidates.parquet")
            if old_cand != new_cand:
                raise ValueError("candidates checksum changed on replay")
        if stage == "retrieve":
            old_cand = metadata.get("retrieve_checksums", {}).get("candidates.parquet")
            new_cand = updated.get("retrieve_checksums", {}).get("candidates.parquet")
            if old_cand is not None and old_cand != new_cand:
                raise ValueError("candidates checksum changed on replay; use a new run_id")
        _write_json(staging / "metadata.json", updated)
        _publish_updates(staging, root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "output_dir": root,
        "metadata": updated,
        "stage": stage,
        "summary": updated.get("evaluation", {}).get("sources"),
    }


__all__ = ["RR_STAGES", "retailrocket_output_dir", "run_retailrocket"]
