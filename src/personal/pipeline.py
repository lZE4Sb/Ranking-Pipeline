"""Персональные рекомендации RetailRocket (этап 12): ALS, гибрид, признаки и ранжирование."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from src.data.contracts import ITEM_ID, REQUEST_ID
from src.hybrid import (
    _peak_memory_bytes,
    _publish_updates,
    _read_json,
    _require_new_root,
    _staging_dir,
    _write_json,
)
from src.retailrocket.evaluation import add_goal_diagnostics, evaluate_source
from src.retailrocket.io import DAY_MS, EVENT_TO_TYPE, cutoff_ms, parse_cutoff
from src.retailrocket.prepare import REQUEST_COLUMNS, task_parameters
from src.retailrocket.sources import (
    CANDIDATE_COLUMNS as RR_CANDIDATE_COLUMNS,
    build_index,
    build_user_recents,
    generate_chunk,
)
from src.personal.als import (
    exact_topk,
    fit_snapshot,
    load_snapshot,
    save_snapshot,
    score_batch,
    slice_checksums,
)


PERSONAL_STAGES = (
    "prepare",
    "als",
    "retrieve",
    "features",
    "rank",
    "apply",
    "evaluate",
    "all",
)
CONTROL_SOURCES = ("pop", "recent_then_pop", "novel_only_pop")
ALS_SOURCES = ("als", "hybrid", "novel_als")
ALLOWED_SOURCES = CONTROL_SOURCES + ALS_SOURCES
NOVEL_SOURCES = ("novel_only_pop", "novel_als")
PERSONAL_CANDIDATE_COLUMNS = [
    *RR_CANDIDATE_COLUMNS,
    "origin_score",
    "origin_rank",
    "score_type",
    "fallback_reason",
    "filter_reason",
    "als_dot",
]
PERSONAL_CANDIDATE_SCHEMA = {
    "task": pl.String,
    "request_id": pl.String,
    "source": pl.String,
    "protocol": pl.String,
    "item_id": pl.String,
    "source_score": pl.Float64,
    "source_rank": pl.Int64,
    "final_rank": pl.Int64,
    "origin": pl.String,
    "backfilled": pl.Boolean,
    "origin_score": pl.Float64,
    "origin_rank": pl.Int64,
    "score_type": pl.String,
    "fallback_reason": pl.String,
    "filter_reason": pl.String,
    "als_dot": pl.Float64,
}
RANKED_CANDIDATE_COLUMNS = [*PERSONAL_CANDIDATE_COLUMNS, "hybrid_rank", "ranker_score"]


def _mode_name(debug: bool) -> str:
    return "debug" if debug else "full"


def _tag_for(cutoff_utc: str, split: str) -> str:
    return f"{cutoff_utc[:10]}_{split}"


def _policy_snapshot(cfg) -> dict:
    p = OmegaConf.to_container(cfg.personal, resolve=True)
    p = dict(p)
    for key in ("run_id", "output_root", "model", "reuse_from"):
        p.pop(key, None)
    return {"seed": int(cfg.general.seed), "debug": bool(cfg.general.debug), "personal": p}


def _library_versions(with_implicit: bool = False) -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    names = ["numpy", "polars", "catboost", "scipy", "threadpoolctl"]
    if with_implicit:
        names.append("implicit")
    for name in names:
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


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checksums(root: Path, names: list[str]) -> dict:
    out = {}
    for name in names:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing artifact: {path}")
        out[name] = _sha256_file(path)
    return out


def _verify_checks(meta: dict, root: Path, key: str, names: list[str] | None = None) -> None:
    stored = meta.get(key, {})
    items = stored if names is None else {n: stored.get(n) for n in names}
    for name, expected in items.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing artifact: {path}")
        if not expected or _sha256_file(path) != expected:
            raise ValueError(f"{name} checksum mismatch")


def personal_output_dir(cfg, debug: bool) -> Path:
    p = cfg.personal
    return Path(p.output_root) / _mode_name(debug) / str(p.run_id)


def _slice_entries(cfg) -> list[dict]:
    entries = []
    seen = set()
    for raw in cfg.personal.slices:
        slice_dir = Path(str(raw.slice_dir))
        split = str(raw.split)
        cutoff_utc = str(raw.cutoff_utc)
        parse_cutoff(cutoff_utc)
        if split not in ("train", "validation"):
            raise ValueError("personal slice split must be train or validation")
        tag = str(raw.get("tag") or _tag_for(cutoff_utc, split))
        if tag in seen:
            raise ValueError(f"duplicate personal slice tag {tag!r}")
        seen.add(tag)
        entries.append(
            {
                "tag": tag,
                "slice_dir": str(slice_dir),
                "split": split,
                "cutoff_utc": cutoff_utc,
                "cutoff_ms": cutoff_ms(parse_cutoff(cutoff_utc)),
            }
        )
    entries.sort(key=lambda e: (e["cutoff_ms"], e["tag"]))
    return entries


def _validate_slice(entry: dict, cfg) -> dict:
    slice_dir = Path(entry["slice_dir"])
    info = slice_checksums(slice_dir)
    meta = info["metadata"]
    if meta.get("task") != "personal":
        raise ValueError(f"{entry['tag']}: slice task must be personal")
    if meta.get("test_used") is not False:
        raise ValueError(f"{entry['tag']}: slice test_used must be false")
    if meta.get("split") != entry["split"]:
        raise ValueError(f"{entry['tag']}: slice split differs from config")
    if meta.get("cutoff_utc") != entry["cutoff_utc"]:
        raise ValueError(f"{entry['tag']}: slice cutoff differs from config")
    if int(meta["cutoff_ms"]) != int(entry["cutoff_ms"]):
        raise ValueError(f"{entry['tag']}: slice cutoff_ms differs from config")
    expected_start = int(entry["cutoff_ms"]) - int(cfg.personal.history_days) * DAY_MS
    if int(meta["history_start_ms"]) != expected_start:
        raise ValueError(f"{entry['tag']}: slice history window differs from config")
    # Сверяем границы с исходным конфигом этапа 11, включая конец горизонта.
    saved = meta.get("retailrocket_config", {})
    if saved.get("debug") != cfg.general.debug or meta.get("debug") != cfg.general.debug:
        raise ValueError("slice debug mode differs from personal run")
    if cfg.general.debug and saved.get("seed") != cfg.general.seed:
        raise ValueError("slice debug seed differs from personal run")
    params = task_parameters(OmegaConf.create({
        "general": {"debug": saved["debug"], "seed": saved["seed"]},
        "retailrocket": saved["retailrocket"],
    }))
    for field in ("task", "split", "cutoff_ms", "history_start_ms", "horizon_end_ms"):
        if params[field] != meta.get(field):
            raise ValueError(f"{entry['tag']}: inconsistent slice {field}")
    expected = meta["prepare_checksums"].get("judgments.parquet")
    if not expected:
        raise ValueError("missing judgments.parquet checksum")
    info["judgments_sha256"] = expected  # только из metadata, файл пока не читаем
    return info


def _slice_manifest(cfg) -> dict:
    slices_meta = {}
    for entry in _slice_entries(cfg):
        info = _validate_slice(entry, cfg)
        meta = info["metadata"]
        slices_meta[entry["tag"]] = {
            **entry,
            "slice_run_id": info["slice_run_id"],
            "checksums": info["checksums"],
            "judgments_sha256": info["judgments_sha256"],
            "horizon_end_ms": meta["horizon_end_ms"],
            "events_sha256": meta["data_identity"]["sha256"],
            "users_28d": meta.get("diagnostics", {}).get("users_28d"),
            "catalog": meta.get("diagnostics", {}).get("catalog"),
        }
    if len({e["events_sha256"] for e in slices_meta.values()}) != 1:
        raise ValueError("personal slices use different events files")
    if "model" in cfg.personal:
        for entry in slices_meta.values():
            _prior_train(slices_meta, entry)
    return slices_meta


def _prior_train(slices, target):
    prior = []
    for tag, entry in slices.items():
        if entry["split"] != "train" or entry["cutoff_ms"] >= target["cutoff_ms"]:
            continue
        if entry["horizon_end_ms"] > target["cutoff_ms"]:
            raise ValueError(f"{tag}: training horizon overlaps {target['tag']}")
        prior.append((tag, entry))
    return prior


def _read_judgments(entry):
    path = Path(entry["slice_dir"]) / "judgments.parquet"
    if _sha256_file(path) != entry["judgments_sha256"]:
        raise ValueError(f"{entry['tag']}: judgments.parquet checksum mismatch")
    return pl.read_parquet(path)


def _prepare_stage(cfg, root: Path, metadata: dict) -> dict:
    t0 = time.perf_counter()
    slices_meta = _slice_manifest(cfg)
    metadata = dict(metadata)
    metadata["slices"] = slices_meta
    metadata["history_days"] = int(cfg.personal.history_days)
    timings = dict(metadata.get("timings", {}))
    timings["prepare_sec"] = time.perf_counter() - t0
    metadata["timings"] = timings
    return metadata


def _reuse_upstream(cfg, root: Path, metadata: dict) -> dict:
    """Скопировать ALS/retrieve/features из parent-запуска с проверкой хешей."""
    reuse_from = cfg.personal.get("reuse_from")
    if reuse_from is None:
        return metadata
    source_root = Path(str(reuse_from))
    src_meta_path = source_root / "metadata.json"
    if not src_meta_path.is_file():
        raise FileNotFoundError(f"reuse_from metadata not found: {src_meta_path}")
    src_meta = _read_json(src_meta_path)
    if src_meta.get("format_version") != 2:
        raise ValueError("reuse_from requires personal format_version=2")
    if src_meta.get("test_used") is not False:
        raise ValueError("reuse_from must have test_used=false")
    if src_meta.get("debug") != metadata.get("debug"):
        raise ValueError("reuse_from debug differs from target run")
    if src_meta.get("personal_config") != _policy_snapshot(cfg):
        raise ValueError("reuse_from config differs from target config")
    if src_meta.get("slices") != metadata.get("slices"):
        raise ValueError("reuse_from slice manifest differs from target slices")
    src_checks = src_meta.get("artifact_checksums", {})
    if not src_checks:
        raise ValueError("reuse_from artifact checksums missing")
    reused_files = {}
    for tag in metadata["slices"]:
        # ALS snapshot
        als_entry = src_meta.get("als", {}).get(tag)
        if not isinstance(als_entry, dict):
            raise ValueError(f"reuse_from missing ALS for {tag}")
        src_als = source_root / tag / "als"
        dst_als = root / tag / "als"
        if not src_als.is_dir():
            raise ValueError(f"reuse_from missing ALS directory for {tag}")
        dst_als.mkdir(parents=True, exist_ok=True)
        expected_meta = als_entry.get("metadata_sha256")
        if not expected_meta or _sha256_file(src_als / "metadata.json") != expected_meta:
            raise ValueError(f"reuse_from ALS metadata checksum mismatch for {tag}")
        if src_checks.get(f"{tag}/als/metadata.json") != expected_meta:
            raise ValueError(f"reuse_from manifest ALS metadata checksum mismatch for {tag}")
        for name, expected in als_entry.get("artifact_sha256", {}).items():
            src_file = src_als / name
            if not src_file.is_file() or _sha256_file(src_file) != expected:
                raise ValueError(f"reuse_from ALS artifact checksum mismatch: {tag}/{name}")
            if src_checks.get(f"{tag}/als/{name}") != expected:
                raise ValueError(f"reuse_from manifest ALS checksum mismatch: {tag}/{name}")
        shutil.copytree(src_als, dst_als, dirs_exist_ok=True)
        # Candidate table
        ret_entry = src_meta.get("retrieval", {}).get(tag)
        if not isinstance(ret_entry, dict):
            raise ValueError(f"reuse_from missing retrieval for {tag}")
        cand_expected = ret_entry.get("artifact_sha256", {}).get("candidates.parquet")
        src_cand = source_root / tag / "candidates.parquet"
        if not cand_expected or not src_cand.is_file() or _sha256_file(src_cand) != cand_expected:
            raise ValueError(f"reuse_from candidates checksum mismatch for {tag}")
        if src_checks.get(f"{tag}/candidates.parquet") != cand_expected:
            raise ValueError(f"reuse_from manifest candidates checksum mismatch for {tag}")
        dst_cand = root / tag / "candidates.parquet"
        dst_cand.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_cand, dst_cand)
        # Feature table
        feat_entry = src_meta.get("features", {}).get(tag)
        if not isinstance(feat_entry, dict):
            raise ValueError(f"reuse_from missing features for {tag}")
        feat_expected = feat_entry.get("features_sha256")
        src_feat = source_root / tag / "features.parquet"
        if not feat_expected or not src_feat.is_file() or _sha256_file(src_feat) != feat_expected:
            raise ValueError(f"reuse_from features checksum mismatch for {tag}")
        if src_checks.get(f"{tag}/features.parquet") != feat_expected:
            raise ValueError(f"reuse_from manifest features checksum mismatch for {tag}")
        if feat_entry.get("candidates_sha256") != cand_expected:
            raise ValueError(f"reuse_from feature candidates provenance mismatch for {tag}")
        if feat_entry.get("als_metadata_sha256") != expected_meta:
            raise ValueError(f"reuse_from feature ALS provenance mismatch for {tag}")
        dst_feat = root / tag / "features.parquet"
        shutil.copy2(src_feat, dst_feat)
        reused_files[tag] = {
            "als_metadata_sha256": expected_meta,
            "candidates_sha256": cand_expected,
            "features_sha256": feat_expected,
        }
    out = dict(metadata)
    out["als"] = {tag: dict(src_meta["als"][tag]) for tag in metadata["slices"]}
    out["retrieval"] = {tag: dict(src_meta["retrieval"][tag]) for tag in metadata["slices"]}
    out["features"] = {tag: dict(src_meta["features"][tag]) for tag in metadata["slices"]}
    out["reuse"] = {
        "from_dir": str(source_root),
        "from_run_id": src_meta.get("run_id"),
        "from_metadata_sha256": _sha256_file(src_meta_path),
        "stages": ["als", "retrieve", "features"],
        "files": reused_files,
    }
    return out


def _als_stage(cfg, root: Path, metadata: dict) -> dict:
    from src.personal.als import ALS_ARTIFACT_FILES

    t0 = time.perf_counter()
    als_cfg = cfg.personal.als
    als_meta = {}
    for tag, entry in metadata["slices"].items():
        info = _validate_slice(entry, cfg)
        if info["checksums"] != entry["checksums"]:
            raise ValueError(f"{tag}: slice checksums changed")
        if tag in metadata.get("als", {}):
            reused = metadata["als"][tag]
            als_dir = root / tag / "als"
            meta_path = als_dir / "metadata.json"
            if not meta_path.is_file() or _sha256_file(meta_path) != reused.get(
                "metadata_sha256"
            ):
                raise ValueError(f"{tag}: ALS metadata checksum mismatch")
            for name in ALS_ARTIFACT_FILES:
                path = als_dir / name
                expected = reused.get("artifact_sha256", {}).get(name)
                if not expected or not path.is_file() or _sha256_file(path) != expected:
                    raise ValueError(f"{tag}: ALS artifact checksum mismatch: {name}")
            als_meta[tag] = reused
            continue
        data, snap_info = fit_snapshot(
            entry["slice_dir"],
            target_ms=int(entry["cutoff_ms"]),
            history_start_ms=int(entry["cutoff_ms"])
            - int(cfg.personal.history_days) * DAY_MS,
            als_cfg=als_cfg,
        )
        snap_meta = save_snapshot(data, snap_info, root / tag)
        als_meta[tag] = {
            "metadata_sha256": _sha256_file(root / tag / "als" / "metadata.json"),
            "artifact_sha256": snap_meta["artifact_sha256"],
            "users": snap_meta["users"],
            "items": snap_meta["items"],
            "nnz": snap_meta["nnz"],
            "params": snap_meta["params"],
            "library_versions": snap_meta["library_versions"],
            "timings": snap_meta["timings"],
            "tests_used": False,
        }
    metadata = dict(metadata)
    metadata["als"] = als_meta
    timings = dict(metadata.get("timings", {}))
    timings["als_sec"] = time.perf_counter() - t0
    metadata["timings"] = timings
    metadata["test_used"] = False
    return metadata


def _empty_personal_candidates() -> pl.DataFrame:
    return pl.DataFrame(schema=PERSONAL_CANDIDATE_SCHEMA)


def _lookup_scores(
    frame: pl.DataFrame,
    chunk: pl.DataFrame,
    model,
    scores: np.ndarray,
) -> np.ndarray:
    if frame.height == 0:
        return np.empty(0, dtype=np.float32)
    req_rows = pl.DataFrame(
        {
            REQUEST_ID: chunk[REQUEST_ID].to_list(),
            "_row": list(range(chunk.height)),
        },
        schema={REQUEST_ID: pl.String, "_row": pl.Int64},
    )
    item_rows = pl.DataFrame(
        {
            ITEM_ID: list(model.item_ids),
            "_iid": list(range(len(model.item_ids))),
        },
        schema={ITEM_ID: pl.String, "_iid": pl.Int64},
    )
    joined = (
        frame.select([REQUEST_ID, ITEM_ID])
        .join(req_rows, on=REQUEST_ID, how="left")
        .join(item_rows, on=ITEM_ID, how="left")
    )
    rows = joined["_row"].fill_null(-1).to_numpy()
    iids = joined["_iid"].fill_null(-1).to_numpy()
    out = np.zeros(frame.height, dtype=np.float32)
    valid = (rows >= 0) & (iids >= 0)
    if valid.any():
        out[valid] = scores[rows[valid], iids[valid]]
    return out


def _add_control_columns(
    frame: pl.DataFrame,
    chunk: pl.DataFrame,
    model,
    scores: np.ndarray,
) -> pl.DataFrame:
    if frame.height == 0:
        return _empty_personal_candidates()
    als_dot = _lookup_scores(frame, chunk, model, scores)
    source_types = {
        "last_ts": "last_ts",
        "pop": "pop_views",
    }
    score_type = (
        pl.when(pl.col("origin") == "recent")
        .then(pl.lit("last_ts"))
        .when(pl.col("origin").is_in(["pop", "pop_backfill", "pop_filtered"]))
        .then(pl.lit("pop_views"))
        .otherwise(pl.lit("unknown"))
    )
    return frame.with_columns(
        pl.col("source_score").alias("origin_score"),
        pl.col("source_rank").alias("origin_rank"),
        score_type.alias("score_type"),
        pl.lit("").alias("fallback_reason"),
        pl.lit("").alias("filter_reason"),
        pl.Series("als_dot", als_dot.astype(np.float64)),
    ).select(PERSONAL_CANDIDATE_COLUMNS)


def _candidate_row(
    *,
    task: str,
    rid: str,
    source: str,
    protocol: str,
    item_id: str,
    origin: str,
    final_rank: int,
    origin_rank: int,
    score: float,
    score_type: str,
    als_dot: float,
    backfilled: bool = False,
    fallback_reason: str = "",
    filter_reason: str = "",
) -> dict:
    return {
        "task": task,
        "request_id": rid,
        "source": source,
        "protocol": protocol,
        "item_id": item_id,
        "source_score": float(score),
        "source_rank": int(final_rank),
        "final_rank": int(final_rank),
        "origin": origin,
        "backfilled": bool(backfilled),
        "origin_score": float(score),
        "origin_rank": int(origin_rank),
        "score_type": score_type,
        "fallback_reason": fallback_reason,
        "filter_reason": filter_reason,
        "als_dot": float(als_dot),
    }


def _generate_als_chunk(
    chunk: pl.DataFrame,
    *,
    model,
    scores: np.ndarray,
    index: dict,
    recents_by_user: dict[str, list[tuple[str, int, int]]],
    sources: list[str],
    list_size: int,
) -> pl.DataFrame:
    task = "personal"
    rows: list[dict] = []
    pop_items: list[str] = index["pop_items"]
    pop_scores: list[int] = index["pop_scores"]
    pop_rank = {it: i for i, it in enumerate(pop_items, start=1)}
    item_to_iid = model.item_to_uid
    n_items = len(model.item_ids)
    for row_idx, (rid, user_id) in enumerate(
        chunk.select([REQUEST_ID, "user_id"]).iter_rows()
    ):
        user_id = str(user_id)
        uid = model.user_to_uid.get(user_id)
        reason = ""
        if uid is None:
            reason = "unknown_user"
        elif model.row_nnz(user_id) == 0:
            reason = "zero_user_row"
        score_row = scores[row_idx]
        if reason:
            past = set()
            als_ids: list[int] = []
            unseen_ids: list[int] = []
        else:
            start = model.matrix.indptr[uid]
            end = model.matrix.indptr[uid + 1]
            past = set(int(x) for x in model.matrix.indices[start:end])
            als_ids_arr, _ = exact_topk(score_row, list_size)
            unseen_arr, _ = exact_topk(score_row, list_size, banned=past)
            als_ids = [int(x) for x in als_ids_arr]
            unseen_ids = [int(x) for x in unseen_arr]
        seen_items = {model.item_ids[i] for i in past}

        def dot_of(iid: int) -> float:
            return float(score_row[iid]) if 0 <= iid < n_items else 0.0

        if "als" in sources:
            if reason:
                for rank, (item_id, score) in enumerate(
                    zip(pop_items[:list_size], pop_scores[:list_size]), start=1
                ):
                    rows.append(
                        _candidate_row(
                            task=task,
                            rid=str(rid),
                            source="als",
                            protocol="main",
                            item_id=item_id,
                            origin="pop_fallback",
                            final_rank=rank,
                            origin_rank=rank,
                            score=float(score),
                            score_type="pop_views",
                            als_dot=0.0,
                            backfilled=True,
                            fallback_reason=reason,
                        )
                    )
            else:
                for rank, iid in enumerate(als_ids, start=1):
                    item_id = model.item_ids[iid]
                    rows.append(
                        _candidate_row(
                            task=task,
                            rid=str(rid),
                            source="als",
                            protocol="main",
                            item_id=item_id,
                            origin="als",
                            final_rank=rank,
                            origin_rank=rank,
                            score=dot_of(iid),
                            score_type="als_dot",
                            als_dot=dot_of(iid),
                        )
                    )
        if "novel_als" in sources:
            if reason:
                filtered = [
                    (it, sc, r)
                    for it, sc, r in zip(
                        pop_items[:list_size],
                        pop_scores[:list_size],
                        range(1, min(len(pop_items), list_size) + 1),
                    )
                    if it not in seen_items
                ]
                for rank, (item_id, score, orank) in enumerate(filtered, start=1):
                    rows.append(
                        _candidate_row(
                            task=task,
                            rid=str(rid),
                            source="novel_als",
                            protocol="novel",
                            item_id=item_id,
                            origin="pop_filtered_fallback",
                            final_rank=rank,
                            origin_rank=orank,
                            score=float(score),
                            score_type="pop_views",
                            als_dot=0.0,
                            backfilled=True,
                            fallback_reason=reason,
                            filter_reason="history_excluded",
                        )
                    )
            else:
                for rank, iid in enumerate(unseen_ids, start=1):
                    item_id = model.item_ids[iid]
                    rows.append(
                        _candidate_row(
                            task=task,
                            rid=str(rid),
                            source="novel_als",
                            protocol="novel",
                            item_id=item_id,
                            origin="als_unseen",
                            final_rank=rank,
                            origin_rank=rank,
                            score=dot_of(iid),
                            score_type="als_dot",
                            als_dot=dot_of(iid),
                            filter_reason="history_excluded",
                        )
                    )
        if "hybrid" in sources:
            recents = recents_by_user.get(user_id, [])
            selected: set[str] = set()
            rank = 0
            for item_id, last_ts, rrank in recents:
                if rank >= list_size:
                    break
                if item_id in selected:
                    continue
                rank += 1
                selected.add(item_id)
                iid = item_to_iid.get(item_id)
                rows.append(
                    _candidate_row(
                        task=task,
                        rid=str(rid),
                        source="hybrid",
                        protocol="main",
                        item_id=item_id,
                        origin="recent",
                        final_rank=rank,
                        origin_rank=rrank,
                        score=float(last_ts),
                        score_type="last_ts",
                        als_dot=dot_of(iid) if iid is not None else 0.0,
                    )
                )
            if not reason:
                added_unseen = 0
                for unseen_rank, iid in enumerate(unseen_ids, start=1):
                    if added_unseen >= 50 or rank >= list_size:
                        break
                    item_id = model.item_ids[iid]
                    if item_id in selected:
                        continue
                    rank += 1
                    added_unseen += 1
                    selected.add(item_id)
                    rows.append(
                        _candidate_row(
                            task=task,
                            rid=str(rid),
                            source="hybrid",
                            protocol="main",
                            item_id=item_id,
                            origin="als_unseen",
                            final_rank=rank,
                            origin_rank=unseen_rank,
                            score=dot_of(iid),
                            score_type="als_dot",
                            als_dot=dot_of(iid),
                        )
                    )
            if rank < list_size:
                fallback_origin = "pop_fallback" if reason else "pop_backfill"
                for item_id, score in zip(pop_items, pop_scores):
                    if rank >= list_size:
                        break
                    if item_id in selected:
                        continue
                    rank += 1
                    selected.add(item_id)
                    iid = item_to_iid.get(item_id)
                    rows.append(
                        _candidate_row(
                            task=task,
                            rid=str(rid),
                            source="hybrid",
                            protocol="main",
                            item_id=item_id,
                            origin=fallback_origin,
                            final_rank=rank,
                            origin_rank=pop_rank[item_id],
                            score=float(score),
                            score_type="pop_views",
                            als_dot=(
                                dot_of(iid) if iid is not None and not reason else 0.0
                            ),
                            backfilled=True,
                            fallback_reason=reason,
                        )
                    )
    if not rows:
        return _empty_personal_candidates()
    return pl.DataFrame(
        rows, schema=PERSONAL_CANDIDATE_SCHEMA, orient="row"
    ).sort([REQUEST_ID, "source", "final_rank"])


def _validate_chunk(
    frame: pl.DataFrame,
    chunk: pl.DataFrame,
    *,
    sources: list[str],
    catalog_ids: set[str],
    list_size: int,
) -> None:
    if frame.height == 0:
        return
    if frame.columns != PERSONAL_CANDIDATE_COLUMNS:
        raise ValueError("unexpected personal candidate columns")
    if frame.null_count().to_numpy().sum():
        raise ValueError("personal candidates contain nulls")
    if set(frame["source"].to_list()) - set(sources):
        raise ValueError("unexpected personal source")
    chunk_ids = set(chunk[REQUEST_ID].to_list())
    if set(frame[REQUEST_ID].to_list()) - chunk_ids:
        raise ValueError("personal candidates contain foreign request_id")
    if not frame[ITEM_ID].is_in(list(catalog_ids)).all():
        raise ValueError("personal candidate outside catalog")
    if frame.select([REQUEST_ID, "source", ITEM_ID]).n_unique() != frame.height:
        raise ValueError("duplicate request/source/item")
    grouped = frame.group_by([REQUEST_ID, "source"]).agg(
        pl.len().alias("n"),
        pl.col("final_rank").min().alias("lo"),
        pl.col("final_rank").max().alias("hi"),
        pl.col("final_rank").n_unique().alias("ur"),
        pl.col(ITEM_ID).n_unique().alias("ui"),
    )
    bad = grouped.filter(
        (pl.col("n") > list_size)
        | (pl.col("lo") != 1)
        | (pl.col("hi") != pl.col("n"))
        | (pl.col("ur") != pl.col("n"))
        | (pl.col("ui") != pl.col("n"))
    )
    if bad.height:
        raise ValueError(f"invalid personal candidate ranks: {bad.head(1).to_dicts()}")


def _retrieve_stage(cfg, root: Path, metadata: dict) -> dict:
    t0 = time.perf_counter()
    sources = [str(s) for s in cfg.personal.sources]
    list_size = int(cfg.personal.list_size)
    chunk_size = int(cfg.personal.chunk_size)
    control_sources = [s for s in sources if s in CONTROL_SOURCES]
    als_sources = [s for s in sources if s in ALS_SOURCES]
    diagnostics = {}
    for tag, entry in metadata["slices"].items():
        t_slice = time.perf_counter()
        info = _validate_slice(entry, cfg)
        if info["checksums"] != entry["checksums"]:
            raise ValueError(f"{tag}: slice checksums changed")
        if tag in metadata.get("retrieval", {}):
            reused = metadata["retrieval"][tag]
            cand_path = root / tag / "candidates.parquet"
            expected = reused.get("artifact_sha256", {}).get("candidates.parquet")
            if not expected or not cand_path.is_file() or _sha256_file(cand_path) != expected:
                raise ValueError(f"{tag}: candidates.parquet checksum mismatch")
            diagnostics[tag] = reused
            continue
        als_dir = root / tag / "als"
        model = load_snapshot(als_dir)
        if model.metadata.get("cutoff_ms") != entry["cutoff_ms"]:
            raise ValueError(f"{tag}: ALS cutoff differs from slice")
        if model.metadata.get("split") != entry["split"]:
            raise ValueError(f"{tag}: ALS split differs from slice")
        if model.metadata.get("slice_checksums") != entry["checksums"]:
            raise ValueError(f"{tag}: ALS slice checksums differ from slice")
        slice_dir = Path(entry["slice_dir"])
        requests = pl.read_parquet(slice_dir / "requests.parquet").select(REQUEST_COLUMNS)
        if requests.height:
            requests = requests.sort(REQUEST_ID)
        history = pl.read_parquet(slice_dir / "history_events.parquet")
        catalog = pl.read_parquet(slice_dir / "catalog.parquet")
        catalog_ids = set(catalog[ITEM_ID].to_list())
        index = build_index(
            history,
            requests,
            {"task": "personal", "cutoff_ms": int(entry["cutoff_ms"]), "list_size": list_size},
        )
        recents_by_user: dict[str, list[tuple[str, int, int]]] = {}
        if index["recents"].height:
            for user_id, item_id, last_ts, rrank in index["recents"].select(
                ["user_id", "item_id", "last_ts", "recent_rank"]
            ).iter_rows():
                if int(rrank) <= list_size:
                    recents_by_user.setdefault(str(user_id), []).append(
                        (str(item_id), int(last_ts), int(rrank))
                    )
        parts_dir = root / ".candidate_parts"
        if parts_dir.exists():
            shutil.rmtree(parts_dir)
        parts_dir.mkdir(parents=True)
        parts: list[Path] = []
        rows_total = 0
        fallback_counts = {"unknown_user": 0, "zero_user_row": 0}
        t_chunks = time.perf_counter()
        for idx, start in enumerate(range(0, requests.height, chunk_size)):
            chunk = requests.slice(start, chunk_size)
            if chunk.height == 0:
                continue
            frames = []
            scores = score_batch(model, chunk["user_id"].to_list())
            if not np.isfinite(scores).all():
                raise ValueError("non-finite ALS scores")
            if control_sources:
                controls = generate_chunk(
                    chunk, index, sources=control_sources, list_size=list_size
                )
                if controls.height:
                    controls = _add_control_columns(controls, chunk, model, scores)
                    frames.append(controls)
            if als_sources:
                als_frame = _generate_als_chunk(
                    chunk,
                    model=model,
                    scores=scores,
                    index=index,
                    recents_by_user=recents_by_user,
                    sources=als_sources,
                    list_size=list_size,
                )
                if als_frame.height:
                    fallback_counts["unknown_user"] += int(
                        als_frame.filter(
                            (pl.col("source") == "als")
                            & (pl.col("fallback_reason") == "unknown_user")
                        )[REQUEST_ID].n_unique()
                    )
                    fallback_counts["zero_user_row"] += int(
                        als_frame.filter(
                            (pl.col("source") == "als")
                            & (pl.col("fallback_reason") == "zero_user_row")
                        )[REQUEST_ID].n_unique()
                    )
                    frames.append(als_frame)
            frame = (
                pl.concat(frames, how="vertical")
                if frames
                else _empty_personal_candidates()
            )
            frame = frame.select(PERSONAL_CANDIDATE_COLUMNS)
            _validate_chunk(
                frame,
                chunk,
                sources=sources,
                catalog_ids=catalog_ids,
                list_size=list_size,
            )
            part = parts_dir / f"part_{idx:05d}.parquet"
            frame.write_parquet(part)
            parts.append(part)
            rows_total += frame.height
        candidates_path = root / tag / "candidates.parquet"
        candidates_path.parent.mkdir(parents=True, exist_ok=True)
        if parts:
            pl.concat([pl.read_parquet(p) for p in parts], how="vertical").write_parquet(
                candidates_path
            )
        else:
            _empty_personal_candidates().write_parquet(candidates_path)
        shutil.rmtree(parts_dir, ignore_errors=True)
        chunk_sec = time.perf_counter() - t_chunks
        cand_sha = _sha256_file(candidates_path)
        diag = {
            "tag": tag,
            "sources": sources,
            "candidate_rows": int(rows_total),
            "chunk_size": chunk_size,
            "chunks": len(parts),
            "fallback_counts": fallback_counts,
            "als_users": model.metadata["users"],
            "als_items": model.metadata["items"],
            "als_nnz": model.metadata["nnz"],
            "als_dictionary_fingerprint": model.metadata["dictionary_fingerprint"],
            "timings": {
                "slice_retrieve_sec": time.perf_counter() - t_slice,
                "chunk_retrieve_sec": chunk_sec,
            },
        }
        diagnostics[tag] = {
            **diag,
            "artifact_sha256": {"candidates.parquet": cand_sha},
        }
    metadata = dict(metadata)
    metadata["retrieval"] = diagnostics
    timings = dict(metadata.get("timings", {}))
    timings["retrieve_sec"] = time.perf_counter() - t0
    metadata["timings"] = timings
    _update_peak(metadata)
    return metadata


def _update_peak(metadata: dict) -> None:
    current = _peak_memory_bytes()
    if current is None:
        return
    previous = metadata.get("peak_memory_bytes")
    metadata["peak_memory_bytes"] = max(int(previous), current) if previous else current


def _paired_from_per_request(
    per_request: pl.DataFrame, source_a: str, source_b: str
) -> dict:
    """Парный bootstrap внутри даты: 10 000 повторов, seed 42 (как в пилоте)."""
    specs = (("recall", 10, "recall_10"), ("recall", 100, "recall_100"), ("mrr", 10, "mrr_10"))
    pivots = []
    for metric, k, name in specs:
        sub = per_request.filter(
            (pl.col("metric") == metric)
            & (pl.col("k") == k)
            & (pl.col("source").is_in([source_a, source_b]))
        )
        pivot = sub.pivot(
            on="source", index=REQUEST_ID, values="value", aggregate_function="first"
        )
        if source_a not in pivot.columns or source_b not in pivot.columns:
            return {}
        valid = pivot.filter(
            pl.col(source_a).is_not_null() & pl.col(source_b).is_not_null()
        ).select([REQUEST_ID, pl.col(source_a).alias("a"), pl.col(source_b).alias("b")]).sort(REQUEST_ID)
        pivots.append((name, valid))
    if any(valid.height == 0 for _, valid in pivots):
        return {}
    req_a = pivots[0][1][REQUEST_ID].to_list()
    for _, valid in pivots[1:]:
        if valid[REQUEST_ID].to_list() != req_a:
            raise ValueError("paired comparison request sets differ across metrics")
    n = len(req_a)
    if n == 0:
        return {}
    delta = np.column_stack(
        [
            valid["a"].to_numpy() - valid["b"].to_numpy()
            for _, valid in pivots
        ]
    )
    rng = np.random.default_rng(42)
    means = np.vstack(
        [
            delta[rng.integers(0, n, size=(100, n))].mean(axis=1)
            for _ in range(100)
        ]
    )
    ci = np.quantile(means, [0.025, 0.975], axis=0)
    return {
        name: {
            "delta": float(delta[:, j].mean()),
            "low": float(ci[0, j]),
            "high": float(ci[1, j]),
            "wins": int((delta[:, j] > 0).sum()),
            "ties": int((delta[:, j] == 0).sum()),
            "losses": int((delta[:, j] < 0).sum()),
        }
        for j, (name, _) in enumerate(pivots)
    }


def _source_protocol(source: str) -> str:
    return "novel" if source in NOVEL_SOURCES else "main"


def _subset_metrics(
    ids: list[str],
    candidates: pl.DataFrame,
    goals: pl.DataFrame,
    catalog_ids: set[str],
    *,
    task: str,
    source: str,
    protocol: str,
    ks: list[int],
    min_label: int,
    list_size: int,
    chunk_size: int,
) -> dict:
    cand = candidates.filter(pl.col(REQUEST_ID).is_in(ids)) if ids else candidates.head(0)
    goals = goals.filter(pl.col(REQUEST_ID).is_in(ids))
    metrics, _ = evaluate_source(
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
    add_goal_diagnostics(metrics, candidates=cand, goals=goals, catalog_ids=catalog_ids)
    return metrics


def _features_stage(cfg, root: Path, metadata: dict) -> dict:
    from src.personal.features import (
        PERSONAL_FEATURE_COLUMNS,
        PERSONAL_SCHEMA_VERSION,
        build_personal_features,
    )

    t0 = time.perf_counter()
    features_meta = {}
    for tag, entry in metadata["slices"].items():
        info = _validate_slice(entry, cfg)
        if info["checksums"] != entry["checksums"]:
            raise ValueError(f"{tag}: slice checksums changed")
        if tag in metadata.get("features", {}):
            reused = metadata["features"][tag]
            if reused.get("schema_version") != PERSONAL_SCHEMA_VERSION:
                raise ValueError(f"{tag}: reused feature schema mismatch")
            if reused.get("feature_names") != list(PERSONAL_FEATURE_COLUMNS):
                raise ValueError(f"{tag}: reused feature names mismatch")
            feat_path = root / tag / "features.parquet"
            expected = reused.get("features_sha256")
            if not expected or not feat_path.is_file() or _sha256_file(feat_path) != expected:
                raise ValueError(f"{tag}: features.parquet checksum mismatch")
            features_meta[tag] = reused
            continue
        ret = metadata.get("retrieval", {}).get(tag, {})
        cand_sha = ret.get("artifact_sha256", {}).get("candidates.parquet")
        if not cand_sha or _sha256_file(root / tag / "candidates.parquet") != cand_sha:
            raise ValueError(f"{tag}: candidates.parquet checksum mismatch")
        als_meta = metadata.get("als", {}).get(tag, {})
        als_meta_path = root / tag / "als" / "metadata.json"
        if not als_meta_path.is_file() or _sha256_file(als_meta_path) != als_meta.get(
            "metadata_sha256"
        ):
            raise ValueError(f"{tag}: ALS metadata checksum mismatch")
        candidates = (
            pl.scan_parquet(root / tag / "candidates.parquet")
            .filter(pl.col("source").is_in(["hybrid", "novel_als"]))
            .select(
                [
                    REQUEST_ID,
                    ITEM_ID,
                    "source",
                    "final_rank",
                    "origin",
                    "als_dot",
                ]
            )
            .collect()
        )
        features, diag = build_personal_features(
            entry["slice_dir"],
            candidates,
            cutoff_ms=int(entry["cutoff_ms"]),
        )
        features_path = root / tag / "features.parquet"
        features.write_parquet(features_path)
        features_meta[tag] = {
            **diag,
            "schema_version": PERSONAL_SCHEMA_VERSION,
            "feature_names": list(PERSONAL_FEATURE_COLUMNS),
            "features_sha256": _sha256_file(features_path),
            "candidates_sha256": cand_sha,
            "als_metadata_sha256": als_meta.get("metadata_sha256"),
            "slice_checksums": info["checksums"],
        }
    metadata = dict(metadata)
    metadata["features"] = features_meta
    timings = dict(metadata.get("timings", {}))
    timings["features_sec"] = time.perf_counter() - t0
    metadata["timings"] = timings
    _update_peak(metadata)
    return metadata


def _empty_frame(schema: dict) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


def _rank_stage(cfg, root: Path, metadata: dict) -> dict:
    from src.personal.features import (
        PERSONAL_FEATURE_COLUMNS,
        PERSONAL_SCHEMA_VERSION,
        build_binary_labels,
    )
    from src.ranking import (
        fit_catboost_ranker,
        prepare_training_set,
        save_ranker_run,
    )

    t0 = time.perf_counter()
    rank_meta = {}
    model_cfg = cfg.personal.model
    for tag, entry in metadata["slices"].items():
        target_ms = int(entry["cutoff_ms"])
        train_entries = _prior_train(metadata["slices"], entry)
        if not train_entries:
            rank_meta[tag] = {"skipped": "no prior train windows"}
            continue
        combined_features = []
        combined_labels = []
        per_slice = []
        input_checksums = {}
        for train_tag, train_entry in train_entries:
            feat_meta = metadata.get("features", {}).get(train_tag, {})
            expected = feat_meta.get("features_sha256")
            features_path = root / train_tag / "features.parquet"
            if not expected or _sha256_file(features_path) != expected:
                raise ValueError(f"{train_tag}: features.parquet checksum mismatch")
            if feat_meta.get("schema_version") != PERSONAL_SCHEMA_VERSION:
                raise ValueError(f"{train_tag}: unexpected feature schema")
            keys = (
                pl.scan_parquet(features_path)
                .select([REQUEST_ID, ITEM_ID])
                .collect()
            )
            judgments = _read_judgments(train_entry)
            labels, raw_labels, label_diag = build_binary_labels(keys, judgments)
            stats = labels.group_by(REQUEST_ID).agg(
                pl.col("label").sum().alias("valid"),
                pl.len().alias("n"),
            )
            informative = stats.filter(
                (pl.col("valid") > 0) & (pl.col("valid") < pl.col("n"))
            )
            informative_ids = informative[REQUEST_ID].to_list()
            groups_before = int(stats.height)
            groups_after = len(informative_ids)
            rows_before = int(keys.height)
            if informative_ids:
                features = (
                    pl.scan_parquet(features_path)
                    .filter(pl.col(REQUEST_ID).is_in(informative_ids))
                    .collect()
                )
                labels = labels.filter(pl.col(REQUEST_ID).is_in(informative_ids))
            else:
                features = pl.read_parquet(features_path).head(0)
                labels = labels.head(0)
            if features.select([REQUEST_ID, ITEM_ID]).to_dicts() != labels.select(
                [REQUEST_ID, ITEM_ID]
            ).to_dicts():
                raise ValueError("features/labels row order mismatch after filter")
            combined_features.append(features)
            combined_labels.append(labels)
            input_checksums[train_tag] = {
                "judgments_sha256": train_entry["judgments_sha256"],
                "horizon_end_ms": train_entry["horizon_end_ms"],
                "features_sha256": expected,
                "candidates_sha256": feat_meta.get("candidates_sha256"),
                "als_metadata_sha256": feat_meta.get("als_metadata_sha256"),
            }
            per_slice.append(
                {
                    "tag": train_tag,
                    "cutoff_utc": train_entry["cutoff_utc"],
                    "rows_before": rows_before,
                    "rows_after": int(features.height),
                    "groups_before": groups_before,
                    "groups_after": groups_after,
                    "rows_dropped_constant": rows_before - int(features.height),
                    "groups_dropped_constant": groups_before - groups_after,
                    **label_diag,
                }
            )
        if not combined_features or sum(f.height for f in combined_features) == 0:
            rank_meta[tag] = {"skipped": "empty training set"}
            continue
        all_features = pl.concat(combined_features, how="vertical")
        all_labels = pl.concat(combined_labels, how="vertical")
        training = prepare_training_set(
            all_features,
            all_labels,
            feature_names=list(PERSONAL_FEATURE_COLUMNS),
            drop_constant_groups=False,
            feature_schema_version=PERSONAL_SCHEMA_VERSION,
            preserve_row_order=True,
        )
        if training.rows_after != training.features.height:
            raise ValueError("unexpected training row count")
        model = fit_catboost_ranker(
            training,
            model_cfg,
            feature_schema_version=PERSONAL_SCHEMA_VERSION,
        )
        stats = {
            "rows_before": training.rows_before,
            "rows_after": training.rows_after,
            "groups_before": training.groups_before,
            "groups_after": training.groups_after,
            "fit_groups": training.groups_after,
            "per_slice": per_slice,
            "train_order": [t for t, _ in train_entries],
        }
        experiment = {
            "model": model,
            "feature_names": list(PERSONAL_FEATURE_COLUMNS),
            "feature_schema_version": PERSONAL_SCHEMA_VERSION,
            "metadata": {
                "source": "personal_v1",
                "target_tag": tag,
                "target_split": entry["split"],
                "target_cutoff_utc": entry["cutoff_utc"],
                "train_tags": [t for t, _ in train_entries],
                "train_cutoffs": [e["cutoff_utc"] for _, e in train_entries],
                "training_stats": stats,
                "input_checksums": input_checksums,
                "test_used": False,
                "validation_used_as_train": False,
            },
            "training_stats": stats,
            "predictions": _empty_frame(
                {REQUEST_ID: pl.String, ITEM_ID: pl.String, "score": pl.Float64}
            ),
            "summary_records": [],
            "comparison": {},
            "per_request": _empty_frame(
                {REQUEST_ID: pl.String, "metric": pl.String, "value": pl.Float64}
            ),
        }
        artifact_dir = root / tag / "ranker"
        paths = save_ranker_run(experiment, cfg, artifact_dir)
        rank_meta[tag] = {
            "metadata_sha256": _sha256_file(paths["metadata"]),
            "model_sha256": _sha256_file(paths["model"]),
            "feature_schema_sha256": _sha256_file(paths["feature_schema"]),
            "train_tags": [t for t, _ in train_entries],
            "training_stats": stats,
            "input_checksums": input_checksums,
            "test_used": False,
        }
    metadata = dict(metadata)
    metadata["rank"] = rank_meta
    timings = dict(metadata.get("timings", {}))
    timings["rank_sec"] = time.perf_counter() - t0
    metadata["timings"] = timings
    _update_peak(metadata)
    return metadata


def _apply_stage(cfg, root: Path, metadata: dict) -> dict:
    from src.personal.features import apply_ranker_to_hybrid
    from src.ranking import load_ranker_run

    t0 = time.perf_counter()
    apply_meta = {}
    for tag, entry in metadata["slices"].items():
        rank_info = metadata.get("rank", {}).get(tag, {})
        if "ranker" not in rank_info and rank_info.get("skipped"):
            apply_meta[tag] = {"skipped": rank_info["skipped"]}
            continue
        ranker_dir = root / tag / "ranker"
        if not (ranker_dir / "metadata.json").is_file():
            raise ValueError(f"{tag}: missing ranker artifact")
        if _sha256_file(ranker_dir / "metadata.json") != rank_info.get("metadata_sha256"):
            raise ValueError(f"{tag}: ranker metadata checksum mismatch")
        feat_meta = metadata.get("features", {}).get(tag, {})
        features_path = root / tag / "features.parquet"
        if _sha256_file(features_path) != feat_meta.get("features_sha256"):
            raise ValueError(f"{tag}: features.parquet checksum mismatch")
        ret = metadata.get("retrieval", {}).get(tag, {})
        cand_sha = ret.get("artifact_sha256", {}).get("candidates.parquet")
        if not cand_sha or _sha256_file(root / tag / "candidates.parquet") != cand_sha:
            raise ValueError(f"{tag}: candidates.parquet checksum mismatch")
        features = pl.read_parquet(features_path)
        hybrid = (
            pl.scan_parquet(root / tag / "candidates.parquet")
            .filter(pl.col("source") == "hybrid")
            .collect()
        )
        if _sha256_file(ranker_dir / "model.cbm") != rank_info["model_sha256"]:
            raise ValueError(f"{tag}: ranker model checksum mismatch")
        loaded = load_ranker_run(ranker_dir)
        ranked, diag = apply_ranker_to_hybrid(loaded, features, hybrid)
        if ranked.height:
            ranked = ranked.select(RANKED_CANDIDATE_COLUMNS).sort(
                [REQUEST_ID, "final_rank"]
            )
        else:
            ranked = _empty_frame(
                {name: dtype for name, dtype in PERSONAL_CANDIDATE_SCHEMA.items()}
                | {"hybrid_rank": pl.Int64, "ranker_score": pl.Float64}
            )
        ranked_path = root / tag / "ranked_candidates.parquet"
        ranked.write_parquet(ranked_path)
        apply_meta[tag] = {
            **diag,
            "sha256": _sha256_file(ranked_path),
            "ranker_metadata_sha256": rank_info.get("metadata_sha256"),
            "features_sha256": feat_meta.get("features_sha256"),
            "candidates_sha256": cand_sha,
            "judgments_not_read": True,
            "timings": {"apply_slice_sec": time.perf_counter() - t0},
        }
    metadata = dict(metadata)
    metadata["apply"] = apply_meta
    timings = dict(metadata.get("timings", {}))
    timings["apply_sec"] = time.perf_counter() - t0
    metadata["timings"] = timings
    _update_peak(metadata)
    return metadata


def _evaluate_stage(cfg, root: Path, metadata: dict) -> dict:
    t0 = time.perf_counter()
    sources = [str(s) for s in cfg.personal.sources]
    ks = [int(k) for k in cfg.personal.metrics.ks]
    min_label = int(cfg.personal.metrics.min_label)
    list_size = int(cfg.personal.list_size)
    chunk_size = int(cfg.personal.chunk_size)
    reports = {}
    for tag, entry in metadata["slices"].items():
        info = _validate_slice(entry, cfg)
        if info["checksums"] != entry["checksums"]:
            raise ValueError(f"{tag}: slice checksums changed")
        ret = metadata.get("retrieval", {}).get(tag, {})
        cand_sha = ret.get("artifact_sha256", {}).get("candidates.parquet")
        if not cand_sha or _sha256_file(root / tag / "candidates.parquet") != cand_sha:
            raise ValueError(f"{tag}: candidates.parquet checksum mismatch")
        slice_dir = Path(entry["slice_dir"])
        requests = pl.read_parquet(slice_dir / "requests.parquet").select([REQUEST_ID])
        ids = sorted(requests[REQUEST_ID].to_list())
        judgments = _read_judgments(entry)
        catalog = pl.read_parquet(slice_dir / "catalog.parquet")
        history = pl.read_parquet(slice_dir / "history_events.parquet")
        catalog_size = int(catalog.height)
        catalog_ids = set(catalog[ITEM_ID].to_list())
        # Для оценки достаточно четырёх столбцов одного источника за раз.
        candidates = pl.scan_parquet(root / tag / "candidates.parquet")
        eval_sources = list(sources)
        ranked_path = root / tag / "ranked_candidates.parquet"
        if ranked_path.is_file():
            apply_info = metadata.get("apply", {}).get(tag, {})
            if not apply_info.get("sha256") or _sha256_file(ranked_path) != apply_info["sha256"]:
                raise ValueError(f"{tag}: ranked_candidates.parquet checksum mismatch")
            eval_sources.append("hybrid_ranked")
        elif metadata.get("apply", {}).get(tag, {}).get("sha256"):
            raise ValueError(f"{tag}: missing ranked candidates")
        # Подгруппы по длине истории 1-2 и 3+ уникальных товара.
        user_counts = (
            history.select(["user_id", "item_id"]).unique().group_by("user_id").len()
            if history.height
            else pl.DataFrame(schema={"user_id": pl.String, "len": pl.Int64})
        )
        req_users = pl.read_parquet(slice_dir / "requests.parquet").select(
            [REQUEST_ID, "user_id"]
        )
        short_ids = set(
            req_users.join(
                user_counts.filter(pl.col("len") <= 2), on="user_id", how="inner"
            )[REQUEST_ID].to_list()
        )
        source_metrics = {}
        per_frames = []
        subgroups = {}
        cols = [REQUEST_ID, ITEM_ID, "final_rank", "backfilled"]
        for source in eval_sources:
            protocol = _source_protocol(source)
            if source == "hybrid_ranked":
                cand = pl.read_parquet(ranked_path, columns=cols)
                keys = [REQUEST_ID, ITEM_ID]
                original = (
                    candidates.filter(pl.col("source") == "hybrid")
                    .select(keys).collect()
                )
                if original.height != cand.height or original.join(
                    cand.select(keys), on=keys, how="anti"
                ).height:
                    raise ValueError(f"{tag}: ranker changed hybrid candidates")
                del original
            else:
                cand = candidates.filter(pl.col("source") == source).select(cols).collect()
            if cand.height:
                if cand.null_count().to_numpy().sum():
                    raise ValueError(f"{tag}: null candidate fields")
                if not cand[ITEM_ID].is_in(list(catalog_ids)).all():
                    raise ValueError(f"{tag}: candidate outside catalog")
                grouped = cand.group_by(REQUEST_ID).agg(
                    pl.len().alias("n"),
                    pl.col("final_rank").min().alias("lo"),
                    pl.col("final_rank").max().alias("hi"),
                    pl.col("final_rank").n_unique().alias("ur"),
                    pl.col(ITEM_ID).n_unique().alias("ui"),
                )
                if not grouped[REQUEST_ID].is_in(ids).all():
                    raise ValueError(f"{tag}: unknown request ids in candidates")
                if grouped.filter(
                    (pl.col("n") > list_size)
                    | (pl.col("lo") != 1)
                    | (pl.col("hi") != pl.col("n"))
                    | (pl.col("ur") != pl.col("n"))
                    | (pl.col("ui") != pl.col("n"))
                ).height:
                    raise ValueError(f"{tag}: invalid candidate ranks/budget")
            if protocol == "novel":
                goals = judgments.filter(pl.col("is_novel")).select(
                    [REQUEST_ID, ITEM_ID, "label"]
                )
            else:
                goals = judgments.select([REQUEST_ID, ITEM_ID, "label"])
            metrics, per_request = evaluate_source(
                ids,
                cand,
                goals,
                catalog_size,
                task="personal",
                source=source,
                protocol=protocol,
                ks=ks,
                min_label=min_label,
                list_size=list_size,
                chunk_size=chunk_size,
            )
            add_goal_diagnostics(
                metrics, candidates=cand, goals=goals, catalog_ids=catalog_ids
            )
            metrics["protocol"] = protocol
            if source == "hybrid":
                hits = (
                    cand.select([REQUEST_ID, ITEM_ID])
                    .join(goals.select([REQUEST_ID, ITEM_ID]), on=[REQUEST_ID, ITEM_ID], how="semi")
                    .group_by(REQUEST_ID).len().rename({"len": "positives"})
                )
                sizes = cand.group_by(REQUEST_ID).len()
                mixed = hits.join(sizes, on=REQUEST_ID).filter(pl.col("positives") < pl.col("len"))
                metrics["groups_nonconstant"] = mixed.height
                metrics["positive_pairs"] = int(hits["positives"].sum())
            source_metrics[source] = metrics
            per_frames.append(per_request)
            scored_ids = sorted(goals[REQUEST_ID].unique().to_list())
            for name, subset in (
                ("history_1_2", [r for r in scored_ids if r in short_ids]),
                ("history_3plus", [r for r in scored_ids if r not in short_ids]),
            ):
                if subset:
                    subgroups.setdefault(source, {})[name] = _subset_metrics(
                        subset,
                        cand,
                        goals,
                        catalog_ids,
                        task="personal",
                        source=source,
                        protocol=protocol,
                        ks=ks,
                        min_label=min_label,
                        list_size=list_size,
                        chunk_size=chunk_size,
                    )
            if source not in NOVEL_SOURCES:
                for name, goal_subset in (
                    ("novel_targets", goals.join(
                        judgments.filter(pl.col("is_novel")).select([REQUEST_ID, ITEM_ID]),
                        on=[REQUEST_ID, ITEM_ID], how="semi"
                    )),
                    ("repeat_targets", goals.join(
                        judgments.filter(~pl.col("is_novel")).select([REQUEST_ID, ITEM_ID]),
                        on=[REQUEST_ID, ITEM_ID], how="semi"
                    )),
                ):
                    sub_ids = sorted(goal_subset[REQUEST_ID].unique().to_list())
                    if sub_ids:
                        subgroups.setdefault(source, {})[name] = _subset_metrics(
                            sub_ids,
                            cand,
                            goal_subset,
                            catalog_ids,
                            task="personal",
                            source=source,
                            protocol="main",
                            ks=ks,
                            min_label=min_label,
                            list_size=list_size,
                            chunk_size=chunk_size,
                        )
            del cand
        per_request_all = (
            pl.concat(per_frames, how="vertical")
            if per_frames
            else pl.DataFrame()
        )
        comparisons = {}
        if "hybrid" in source_metrics and "recent_then_pop" in source_metrics:
            comparisons["hybrid_vs_recent_then_pop"] = _paired_from_per_request(
                per_request_all, "hybrid", "recent_then_pop"
            )
        if "novel_als" in source_metrics and "novel_only_pop" in source_metrics:
            comparisons["novel_als_vs_novel_only_pop"] = _paired_from_per_request(
                per_request_all, "novel_als", "novel_only_pop"
            )
        if "hybrid_ranked" in source_metrics and "hybrid" in source_metrics:
            comparisons["hybrid_ranked_vs_hybrid"] = _paired_from_per_request(
                per_request_all, "hybrid_ranked", "hybrid"
            )
        slice_root = root / tag
        per_request_all.write_parquet(slice_root / "per_request.parquet")
        slice_diag = info["metadata"].get("diagnostics", {})
        summary = {
            "task": "personal",
            "split": entry["split"],
            "cutoff_utc": entry["cutoff_utc"],
            "cutoff_ms": entry["cutoff_ms"],
            "events_sha256": entry.get("events_sha256"),
            "test_used": False,
            "previously_used": entry["split"] == "validation",
            "train_only": entry["split"] == "train",
            "history_unique_events": slice_diag.get("history_unique_events"),
            "catalog": slice_diag.get("catalog"),
            "users_28d": slice_diag.get("users_28d"),
            "distinct_viewed_items": slice_diag.get("distinct_viewed_items"),
            "sources": source_metrics,
            "comparisons": comparisons,
            "subgroups": subgroups,
            "retrieval": metadata.get("retrieval", {}).get(tag),
            "als": metadata.get("als", {}).get(tag),
            "features": {
                k: v for k, v in metadata.get("features", {}).get(tag, {}).items()
                if k != "timings"
            },
            "ranker": metadata.get("rank", {}).get(tag),
            "apply": {
                k: v for k, v in metadata.get("apply", {}).get(tag, {}).items()
                if k != "timings"
            },
            "invariants": {
                "test_used": False,
                "no_duplicates": True,
                "candidate_budget_ok": True,
                "candidates_in_catalog": True,
                "judgments_not_read_by_als_or_retrieve": True,
                "candidate_set_unchanged_by_ranker": True,
                "availability_disabled": True,
            },
        }
        _write_json(slice_root / "metrics.json", {"sources": source_metrics, "comparisons": comparisons, "subgroups": subgroups})
        _write_json(slice_root / "summary.json", summary)
        report_files = ["metrics.json", "summary.json", "per_request.parquet"]
        reports[tag] = _checksums(slice_root, report_files)
    metadata = dict(metadata)
    metadata["evaluation"] = {
        "reports": reports,
        "test_used": False,
        "library_versions": _library_versions(with_implicit=True),
    }
    timings = dict(metadata.get("timings", {}))
    timings["evaluate_sec"] = time.perf_counter() - t0
    metadata["timings"] = timings
    _update_peak(metadata)
    return metadata


def _update_stage_artifact_checksums(metadata: dict, root: Path) -> dict:
    checks = {}
    for path in root.rglob("*"):
        if not path.is_file() or path == root / "metadata.json":
            continue
        rel = path.relative_to(root).as_posix()
        checks[rel] = _sha256_file(path)
    metadata = dict(metadata)
    metadata["artifact_checksums"] = checks
    return metadata


def run_personal(cfg, *, stage: str = "all", output_dir: str | Path | None = None) -> dict:
    if stage not in PERSONAL_STAGES:
        raise ValueError(f"personal stage must be one of {PERSONAL_STAGES}")
    from main import _validate_personal

    _validate_personal(cfg)
    debug = bool(cfg.general.debug)
    root = (
        Path(output_dir)
        if output_dir is not None
        else personal_output_dir(cfg, debug)
    )
    if stage in ("prepare", "all"):
        _require_new_root(root)
        staging = _staging_dir(root.parent)
        try:
            t_all = time.perf_counter()
            OmegaConf.save(cfg, staging / "config.yaml")
            metadata = {
                "run_id": str(cfg.personal.run_id),
                "debug": debug,
                "format_version": 2,
                "model_config": OmegaConf.to_container(cfg.personal.model, resolve=True)
                if "model" in cfg.personal else None,
                "code_version": _code_version(),
                "personal_config": _policy_snapshot(cfg),
                "test_used": False,
                "timings": {},
                "artifact_checksums": {},
            }
            metadata = _prepare_stage(cfg, staging, metadata)
            if cfg.personal.get("reuse_from") is not None:
                metadata = _reuse_upstream(cfg, staging, metadata)
            if stage == "all":
                metadata = _als_stage(cfg, staging, metadata)
                metadata = _retrieve_stage(cfg, staging, metadata)
                if "model" in cfg.personal:
                    metadata = _features_stage(cfg, staging, metadata)
                    metadata = _rank_stage(cfg, staging, metadata)
                    metadata = _apply_stage(cfg, staging, metadata)
                metadata = _evaluate_stage(cfg, staging, metadata)
                metadata["timings"]["all_total_sec"] = time.perf_counter() - t_all
            metadata = _update_stage_artifact_checksums(metadata, staging)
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
            "summary": None,
        }

    if not (root / "metadata.json").exists():
        raise FileNotFoundError(
            f"Нет metadata.json в {root}; сначала выполните prepare или all"
        )
    metadata = _read_json(root / "metadata.json")
    if metadata.get("run_id") != str(cfg.personal.run_id):
        raise ValueError("personal run_id differs from saved run")
    if metadata.get("personal_config") != _policy_snapshot(cfg):
        raise ValueError("personal config differs from saved run; use a new run_id")
    if metadata.get("test_used") is not False:
        raise ValueError("personal run must have test_used=false")
    if metadata.get("format_version") != 2:
        raise ValueError("unverified legacy personal run, use a new run_id")
    manifest = _slice_manifest(cfg)
    if metadata.get("slices") != manifest:
        raise ValueError("personal slice manifest changed")
    metadata["slices"] = manifest  # восстановить хронологию даже после сортировки JSON
    current_model = (
        OmegaConf.to_container(cfg.personal.model, resolve=True)
        if "model" in cfg.personal else None
    )
    if metadata["model_config"] is not None and current_model != metadata["model_config"]:
        raise ValueError("personal.model differs from saved run")
    if not metadata.get("artifact_checksums"):
        raise ValueError("missing artifact checksums")
    _verify_checks(metadata, root, "artifact_checksums")
    published = {"als": "als", "retrieve": "retrieval", "rank": "rank"}
    if stage in published and published[stage] in metadata:
        raise ValueError(f"{stage} already published, use a new run_id")
    if stage == "apply" and "rank" not in metadata:
        raise ValueError("apply requires rank")
    staging = _staging_dir(root.parent)
    try:
        shutil.copytree(root, staging, dirs_exist_ok=True)
        if current_model is not None and metadata["model_config"] is None:
            metadata["model_config"] = current_model
            OmegaConf.save(cfg, staging / "config.yaml")
        t0 = time.perf_counter()
        if stage == "als":
            updated = _als_stage(cfg, staging, metadata)
        elif stage == "retrieve":
            updated = _retrieve_stage(cfg, staging, metadata)
        elif stage in ("features", "rank", "apply"):
            if "model" not in cfg.personal:
                raise ValueError("personal.model is required for features/rank/apply")
            if stage == "features":
                updated = _features_stage(cfg, staging, metadata)
                if "rank" in metadata:
                    for tag, prior in metadata["features"].items():
                        if updated["features"][tag]["features_sha256"] != prior["features_sha256"]:
                            raise ValueError("features changed after rank, use a new run_id")
            elif stage == "rank":
                updated = _rank_stage(cfg, staging, metadata)
            else:
                updated = _apply_stage(cfg, staging, metadata)
        elif stage == "evaluate":
            updated = _evaluate_stage(cfg, staging, metadata)
        else:
            raise ValueError(f"unsupported incremental stage {stage!r}")
        if stage != "evaluate":
            updated.pop("evaluation", None)  # прежний отчёт до следующего evaluate устарел
        updated["timings"][f"{stage}_stage_sec"] = time.perf_counter() - t0
        _update_peak(updated)
        updated = _update_stage_artifact_checksums(updated, staging)
        _write_json(staging / "metadata.json", updated)
        _publish_updates(staging, root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "output_dir": root,
        "metadata": updated,
        "stage": stage,
        "summary": None,
    }


__all__ = ["PERSONAL_STAGES", "personal_output_dir", "run_personal"]
