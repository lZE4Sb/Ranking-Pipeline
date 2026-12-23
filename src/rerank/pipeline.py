"""Оркестрация этапа 09: score -> rerank -> evaluate для Cross-Encoder."""

from __future__ import annotations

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
    _frame_checksum,
    _peak_memory_bytes,
    _publish_updates,
    _read_json,
    _require_new_root,
    _sha256_file,
    _staging_dir,
    _update_peak_memory,
    _write_json,
)
from src.rerank.evaluation import (
    FULL_PROTOCOL,
    JUDGED_PROTOCOL,
    build_bootstrap,
    build_judged_pool_bootstrap,
    compute_ceilings,
    evaluate_full_catalog,
    evaluate_judged_pool,
    output_diagnostics,
    records_table,
)
from src.rerank.inputs import load_verified_hybrid_inputs
from src.rerank.model import (
    CE_MAX_LENGTH,
    CE_MODEL,
    CE_REVISION,
    score_entries,
    text_pair_key,
)
from src.rerank.rerank import build_baseline, rerank_prefix

RERANK_STAGES = ("score", "rerank", "evaluate", "all")
LATENCY_MAX_QUERIES = 64


def _mode_name(debug: bool) -> str:
    return "debug" if debug else "full"


def rerank_output_dir(cfg, debug: bool) -> Path:
    r = cfg.rerank
    return Path(r.output_root) / _mode_name(debug) / str(r.run_id)


def _splits(cfg) -> list[str]:
    return [str(s) for s in cfg.rerank.get("splits", ["train", "validation"])]


def _rerank_config_snapshot(cfg) -> dict:
    r = cfg.rerank
    return {
        "seed": int(cfg.general.seed),
        "debug": bool(cfg.general.debug),
        "data": {
            k: v
            for k, v in OmegaConf.to_container(cfg.data, resolve=True).items()
            if k not in {"raw_dir", "processed_dir"}
        },
        "metrics": OmegaConf.to_container(cfg.metrics, resolve=True),
        "rerank": {
            "hybrid_run": str(r.hybrid_run),
            "judged_pool_benchmark_run": (
                None
                if r.get("judged_pool_benchmark_run") is None
                else str(r.judged_pool_benchmark_run)
            ),
            "sources": [str(s) for s in r.sources],
            "depths": [int(d) for d in r.depths],
            "splits": _splits(cfg),
            "model": str(r.model),
            "revision": str(r.revision),
            "device": str(r.device),
            "max_length": int(r.max_length),
            "batch_size": int(r.batch_size),
            "precision": str(r.precision),
            "local_model": (
                None if r.get("local_model") is None else str(r.local_model)
            ),
        },
    }


def _base_versions() -> dict:
    names = [
        "numpy",
        "polars",
        "torch",
        "transformers",
        "tokenizers",
        "sentence-transformers",
    ]
    out: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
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
        value = result.stdout.strip()
        return value or None
    except Exception:
        return None


def _load_reference(cfg, metadata, *, include_judgments: bool):
    r = cfg.rerank
    return load_verified_hybrid_inputs(
        r.hybrid_run,
        benchmark_run_dir=r.get("judged_pool_benchmark_run"),
        splits=_splits(cfg),
        sources=[str(s) for s in r.sources],
        depths=[int(d) for d in r.depths],
        expected_debug=bool(cfg.general.debug),
        include_judgments=include_judgments,
        stable_metadata=metadata.get("format_version") == 2,
    )


def _collect_score_pairs(ref, cfg) -> tuple[list[dict], list[tuple[str, str]], dict]:
    r = cfg.rerank
    sources = [str(s) for s in r.sources]
    depths = [int(d) for d in r.depths]
    max_depth = max(depths)
    rows: dict[tuple[str, str, str], dict] = {}
    full_pairs: set[tuple[str, str]] = set()
    all_pairs: set[tuple[str, str]] = set()

    def _add(split: str, rid: str, iid: str, phase: str) -> None:
        key = (split, rid, iid)
        if key in rows:
            return
        query_text = ref.query_maps[split][rid]
        title = ref.title_map[iid]
        pair_key = text_pair_key(query_text, title)
        rows[key] = {
            "split": split,
            REQUEST_ID: rid,
            ITEM_ID: iid,
            "query_text": query_text,
            "title": title,
            "pair_key": pair_key,
            "phase": phase,
        }
        all_pairs.add((query_text, title))

    for split in _splits(cfg):
        for source in sources:
            frame = ref.lists[(split, source)].filter(
                pl.col("source_rank") <= max_depth
            )
            for rid, iid in frame.select([REQUEST_ID, ITEM_ID]).iter_rows():
                _add(split, rid, iid, "full_catalog")
                full_pairs.add((ref.query_maps[split][rid], ref.title_map[iid]))
        if ref.judged_pool_enabled:
            frame = ref.judged_pool_lists[split].filter(
                pl.col("source_rank") <= max_depth
            )
            for rid, iid in frame.select([REQUEST_ID, ITEM_ID]).iter_rows():
                _add(split, rid, iid, "judged_pool_extra")
    counts = {
        "pairs_total": len(rows),
        "pairs_full_catalog": sum(
            1 for row in rows.values() if row["phase"] == "full_catalog"
        ),
        "pairs_judged_pool_extra": sum(
            1 for row in rows.values() if row["phase"] == "judged_pool_extra"
        ),
        "unique_text_pairs_total": len(all_pairs),
        "unique_text_pairs_full_catalog": len(full_pairs),
        "unique_text_pairs_judged_pool_extra": len(all_pairs - full_pairs),
    }
    ordered_rows = sorted(
        rows.values(),
        key=lambda row: (row["split"], row[REQUEST_ID], row[ITEM_ID]),
    )
    return ordered_rows, sorted(all_pairs), counts


def _measure_latency(model, ref, cfg) -> dict:
    r = cfg.rerank
    if "train" not in _splits(cfg):
        return {"status": "not_measured", "reason": "train split not configured"}
    source = "rrf" if "rrf" in [str(s) for s in r.sources] else str(r.sources[0])
    frame = ref.lists[("train", source)]
    by_request: dict[str, list[str]] = {}
    for rid, iid in frame.sort([REQUEST_ID, "source_rank"]).select(
        [REQUEST_ID, ITEM_ID]
    ).iter_rows():
        by_request.setdefault(rid, []).append(iid)
    request_ids = sorted(rid for rid, items in by_request.items() if items)
    request_ids = request_ids[:LATENCY_MAX_QUERIES]
    if not request_ids:
        return {"status": "not_measured", "reason": "no train requests"}
    device = str(getattr(model, "device", r.device))
    cuda = device.startswith("cuda")
    torch = getattr(model, "torch", None)
    depths = sorted({int(d) for d in r.depths})
    out = {
        "status": "measured",
        "source": source,
        "split": "train",
        "n_queries": len(request_ids),
        "warmup_queries": 1,
        "batch_size": int(getattr(model, "batch_size", r.batch_size)),
        "device": device,
        "cache_enabled": False,
        "cuda_synchronized": cuda,
        "max_queries_cap": LATENCY_MAX_QUERIES,
        "note": (
            "single-request tokenization+inference latency after 1 warmup "
            "query per depth; same train requests for all N; cache disabled"
        ),
        "by_depth": {},
    }
    for depth in depths:
        pairs_per_request = []
        for rid in request_ids:
            q = ref.query_maps["train"][rid]
            pairs = [
                (q, ref.title_map[iid])
                for iid in by_request[rid][:depth]
            ]
            pairs_per_request.append(pairs)
        warmup = pairs_per_request[0] if pairs_per_request else []
        if warmup:
            model.score_pairs(warmup)
        samples = []
        for pairs in pairs_per_request:
            if cuda and torch is not None:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.score_pairs(pairs)
            if cuda and torch is not None:
                torch.cuda.synchronize()
            samples.append(time.perf_counter() - t0)
        arr = np.asarray(samples, dtype=np.float64)
        out["by_depth"][str(depth)] = {
            "n_queries": len(samples),
            "p50_sec": float(np.percentile(arr, 50)) if arr.size else None,
            "p95_sec": float(np.percentile(arr, 95)) if arr.size else None,
        }
    return out


def _initial_metadata(cfg) -> dict:
    r = cfg.rerank
    return {
        "run_id": str(r.run_id),
        "debug": bool(cfg.general.debug),
        "format_version": 2,
        "code_version": _code_version(),
        "source_run_id": (
            None if r.get("source_run_id") is None else str(r.source_run_id)
        ),
        "rerank_config": _rerank_config_snapshot(cfg),
        "test_used": False,
        "timings": {},
    }


def _verify_reference_metadata(metadata: dict, ref) -> None:
    expected_meta_sha = metadata.get("hybrid_reference", {}).get("metadata_sha256")
    if expected_meta_sha != ref.hybrid_metadata_sha256:
        raise ValueError("hybrid 08 metadata changed; use a new run_id")
    stored = metadata.get("score_input_checksums")
    if stored is None or stored != ref.input_checksums:
        raise ValueError("hybrid 08 inputs changed; use a new run_id")


def _score_stage(cfg, root: Path, metadata: dict, *, scorer=None) -> dict:
    t0 = time.perf_counter()
    r = cfg.rerank
    ref = _load_reference(cfg, metadata, include_judgments=False)
    rows, _unique_pairs, counts = _collect_score_pairs(ref, cfg)
    logits_map, score_info, model_obj = score_entries(
        rows,
        model=str(r.model),
        revision=str(r.revision),
        device=str(r.device),
        max_length=int(r.max_length),
        batch_size=int(r.batch_size),
        cache_dir=str(r.cache_dir),
        model_cache_dir=(
            None if r.get("model_cache_dir") is None else str(r.model_cache_dir)
        ),
        local_model=(
            None if r.get("local_model") is None else str(r.local_model)
        ),
        precision=str(r.precision),
        scorer=scorer,
    )
    score_rows = []
    for row in rows:
        q = row["query_text"]
        t = row["title"]
        key3 = (row["split"], row[REQUEST_ID], row[ITEM_ID])
        if key3 not in logits_map:
            raise ValueError("missing CE logit for required pair")
        value = float(logits_map[key3])
        if not np.isfinite(value):
            raise ValueError("non-finite CE logit")
        score_rows.append(
            {
                "split": row["split"],
                REQUEST_ID: row[REQUEST_ID],
                ITEM_ID: row[ITEM_ID],
                "query_text": q,
                "title": t,
                "pair_key": row["pair_key"],
                "ce_logit": value,
            }
        )
    scores = pl.DataFrame(
        score_rows,
        schema={
            "split": pl.String,
            REQUEST_ID: pl.String,
            ITEM_ID: pl.String,
            "query_text": pl.String,
            "title": pl.String,
            "pair_key": pl.String,
            "ce_logit": pl.Float64,
        },
        orient="row",
    ).sort(["split", REQUEST_ID, ITEM_ID])
    if scores.height and not scores["ce_logit"].is_finite().all():
        raise ValueError("non-finite CE logits in scores table")
    if scores.select(["split", REQUEST_ID, ITEM_ID]).n_unique() != scores.height:
        raise ValueError("duplicate keys in scores table")
    scores_path = root / "scores.parquet"
    scores.write_parquet(scores_path)
    scores_sha = _sha256_file(scores_path)

    latency = None
    vram_peak = None
    if model_obj is not None:
        latency = _measure_latency(model_obj, ref, cfg)
        if hasattr(model_obj, "vram_peak_bytes"):
            vram_peak = model_obj.vram_peak_bytes()
    else:
        latency = {
            "status": "not_measured",
            "reason": "model not loaded because CE cache hit",
        }

    updated = dict(metadata)
    updated.update(
        {
            "adapter": ref.metadata.get("adapter"),
            "task": ref.metadata.get("task"),
            "split_id": ref.metadata.get("split_id"),
            "hybrid_reference": {
                "hybrid_run": str(ref.hybrid_dir),
                "run_id": ref.metadata.get("run_id"),
                "split_id": ref.metadata.get("split_id"),
                "debug": ref.metadata.get("debug"),
                "metadata_sha256": ref.hybrid_metadata_sha256,
                "benchmark_run": (
                    None
                    if r.get("judged_pool_benchmark_run") is None
                    else str(r.judged_pool_benchmark_run)
                ),
                "benchmark_metadata_sha256": (
                    ref.input_checksums.get("benchmark/metadata.json")
                    if ref.judged_pool_enabled
                    else None
                ),
            },
            "score_input_checksums": ref.input_checksums,
            "judged_pool_enabled": bool(ref.judged_pool_enabled),
            "model": {
                "model": str(r.model),
                "revision": str(r.revision),
                "device": str(r.device),
                "max_length": int(r.max_length),
                "batch_size": int(r.batch_size),
                "precision": str(r.precision),
                "local_model": (
                    None if r.get("local_model") is None else str(r.local_model)
                ),
                "tokenization": score_info.get("tokenization"),
                "environment": score_info.get("environment"),
                "model_info": score_info.get("model_info"),
                "vram_peak_bytes": vram_peak,
                "library_versions": _base_versions(),
            },
            "score": {
                "scores_file": "scores.parquet",
                "scores_file_sha256": scores_sha,
                "scores_frame_checksum": _frame_checksum(
                    scores, list(scores.columns)
                ),
                "pairs_total": counts["pairs_total"],
                "pairs_full_catalog": counts["pairs_full_catalog"],
                "pairs_judged_pool_extra": counts["pairs_judged_pool_extra"],
                "unique_text_pairs_total": counts["unique_text_pairs_total"],
                "unique_text_pairs_full_catalog": counts[
                    "unique_text_pairs_full_catalog"
                ],
                "unique_text_pairs_judged_pool_extra": counts[
                    "unique_text_pairs_judged_pool_extra"
                ],
                "cache": score_info,
                "latency": latency,
            },
        }
    )
    timings = dict(metadata.get("timings", {}))
    timings["score_sec"] = time.perf_counter() - t0
    updated["timings"] = timings
    updated["peak_memory_bytes"] = _peak_memory_bytes()
    updated["artifact_checksums"] = {
        **metadata.get("artifact_checksums", {}),
        "scores.parquet": scores_sha,
    }
    return updated


def _load_scores(metadata: dict, root: Path, ref) -> pl.DataFrame:
    path = root / "scores.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"missing scores table: {path}")
    expected = metadata.get("artifact_checksums", {}).get("scores.parquet")
    if not expected or _sha256_file(path) != expected:
        raise ValueError("scores.parquet checksum mismatch")
    scores = pl.read_parquet(path)
    required = [
        "split",
        REQUEST_ID,
        ITEM_ID,
        "query_text",
        "title",
        "pair_key",
        "ce_logit",
    ]
    missing = [c for c in required if c not in scores.columns]
    if missing:
        raise ValueError("scores.parquet missing required columns")
    if "label" in scores.columns:
        raise ValueError("scores.parquet must not contain labels")
    if scores.select(["split", REQUEST_ID, ITEM_ID]).n_unique() != scores.height:
        raise ValueError("scores.parquet has duplicate keys")
    if scores["ce_logit"].null_count() or not scores["ce_logit"].is_finite().all():
        raise ValueError("scores.parquet contains non-finite logits")
    for split, rid, iid, query_text, title in scores.select(
        ["split", REQUEST_ID, ITEM_ID, "query_text", "title"]
    ).iter_rows():
        if split not in ref.query_maps or rid not in ref.query_maps[split]:
            raise ValueError("scores.parquet contains unknown request")
        if iid not in ref.title_map:
            raise ValueError("scores.parquet contains unknown item")
        if ref.query_maps[split][rid] != query_text or ref.title_map[iid] != title:
            raise ValueError("scores.parquet text differs from verified hybrid inputs")
    return scores


def _score_lookup(scores: pl.DataFrame, split: str) -> dict[tuple[str, str], float]:
    subset = scores.filter(pl.col("split") == split)
    return {
        (str(rid), str(iid)): float(value)
        for rid, iid, value in subset.select(
            [REQUEST_ID, ITEM_ID, "ce_logit"]
        ).iter_rows()
    }


def _write_table(root: Path, name: str, frame: pl.DataFrame, checksums: dict, *, scoped: bool) -> None:
    if scoped:
        # Присутствие оценки из другого протокола может выдать наличие разметки.
        frame = frame.with_columns(
            pl.when(pl.col("was_reranked")).then(pl.col("ce_logit")).otherwise(None)
            .alias("ce_logit")
        )
    path = root / name
    frame.write_parquet(path)
    checksums[name] = _sha256_file(path)


def _rerank_stage(cfg, root: Path) -> dict:
    t0 = time.perf_counter()
    metadata = _read_json(root / "metadata.json")
    ref = _load_reference(cfg, metadata, include_judgments=False)
    _verify_reference_metadata(metadata, ref)
    scores = _load_scores(metadata, root, ref)
    r = cfg.rerank
    sources = [str(s) for s in r.sources]
    depths = sorted({int(d) for d in r.depths})
    checksums = dict(metadata.get("artifact_checksums", {}))
    scoped = metadata.get("format_version") == 2
    for split in _splits(cfg):
        lookup = _score_lookup(scores, split)
        fc_baselines = []
        fc_variants = []
        for source in sources:
            source_rows = ref.lists[(split, source)]
            fc_baselines.append(
                build_baseline(
                    source_rows,
                    protocol=FULL_PROTOCOL,
                    split=split,
                    source=source,
                    score_lookup=lookup,
                )
            )
            for depth in depths:
                fc_variants.append(
                    rerank_prefix(
                        source_rows,
                        protocol=FULL_PROTOCOL,
                        split=split,
                        source=source,
                        depth=depth,
                        score_lookup=lookup,
                    )
                )
        baseline_fc = pl.concat(fc_baselines, how="vertical")
        variant_fc = pl.concat(fc_variants, how="vertical")
        _write_table(
            root, f"baseline_full_catalog_{split}.parquet", baseline_fc, checksums, scoped=scoped
        )
        _write_table(
            root, f"reranked_full_catalog_{split}.parquet", variant_fc, checksums, scoped=scoped
        )
        if ref.judged_pool_enabled:
            jp_source = ref.judged_pool_lists[split]
            baseline_jp = build_baseline(
                jp_source,
                protocol=JUDGED_PROTOCOL,
                split=split,
                source="bm25",
                score_lookup=lookup,
            )
            jp_variants = [
                rerank_prefix(
                    jp_source,
                    protocol=JUDGED_PROTOCOL,
                    split=split,
                    source="bm25",
                    depth=depth,
                    score_lookup=lookup,
                )
                for depth in depths
            ]
            variant_jp = pl.concat(jp_variants, how="vertical")
            _write_table(
                root, f"baseline_judged_pool_{split}.parquet", baseline_jp, checksums, scoped=scoped
            )
            _write_table(
                root, f"reranked_judged_pool_{split}.parquet", variant_jp, checksums, scoped=scoped
            )
    updated = dict(metadata)
    updated["artifact_checksums"] = checksums
    updated["reranked_checksums"] = {
        name: sha
        for name, sha in checksums.items()
        if name != "scores.parquet"
    }
    timings = dict(metadata.get("timings", {}))
    timings["rerank_sec"] = time.perf_counter() - t0
    updated["timings"] = timings
    _update_peak_memory(updated)
    return updated


def _load_artifact(metadata: dict, root: Path, name: str) -> pl.DataFrame:
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"missing artifact: {path}")
    expected = metadata.get("artifact_checksums", {}).get(name)
    if not expected or _sha256_file(path) != expected:
        raise ValueError(f"{name} checksum mismatch")
    return pl.read_parquet(path)


def _evaluate_stage(cfg, root: Path) -> dict:
    t0 = time.perf_counter()
    metadata = _read_json(root / "metadata.json")
    ref = _load_reference(cfg, metadata, include_judgments=True)
    _verify_reference_metadata_score_keys = metadata.get("score_input_checksums")
    if _verify_reference_metadata_score_keys is None:
        raise ValueError("metadata missing score_input_checksums")
    if metadata.get("hybrid_reference", {}).get("metadata_sha256") != ref.hybrid_metadata_sha256:
        raise ValueError("hybrid 08 metadata changed; use a new run_id")
    for key, value in _verify_reference_metadata_score_keys.items():
        if ref.input_checksums.get(key) != value:
            raise ValueError("hybrid 08 inputs changed; use a new run_id")
    if metadata.get("evaluation_input_checksums") is not None:
        if metadata["evaluation_input_checksums"] != ref.input_checksums:
            raise ValueError("hybrid 08 evaluation inputs changed; use a new run_id")
    scores = _load_scores(metadata, root, ref)
    r = cfg.rerank
    sources = [str(s) for s in r.sources]
    depths = sorted({int(d) for d in r.depths})
    full_records = []
    full_per_requests = []
    full_ceilings = {}
    full_diags = {}
    full_boot = {"comparisons": [], "cross_comparisons": []}
    jp_records = []
    jp_per_requests = []
    jp_diags = {}
    jp_boot = []

    for split in _splits(cfg):
        ids = sorted(ref.requests[split][REQUEST_ID].to_list())
        judgments = ref.judgments[split]
        baseline_fc = _load_artifact(
            metadata, root, f"baseline_full_catalog_{split}.parquet"
        )
        variants_fc = _load_artifact(
            metadata, root, f"reranked_full_catalog_{split}.parquet"
        )
        frames = {}
        specs = {}
        for source in sources:
            control_frame = baseline_fc.filter(pl.col("source") == source)
            if set(control_frame[REQUEST_ID].to_list()) - set(ids):
                raise ValueError(f"{split}/{source}: control has unknown requests")
            frames[source] = control_frame
            specs[source] = {
                "source": source,
                "depth": None,
                "variant": "control",
            }
            for depth in depths:
                variant_frame = variants_fc.filter(
                    (pl.col("source") == source) & (pl.col("depth") == depth)
                )
                if variant_frame.height:
                    if variant_frame.select([REQUEST_ID, ITEM_ID]).n_unique() != variant_frame.height:
                        raise ValueError(f"{split}/{source} N={depth}: duplicate items")
                method = f"{source}:N={depth}"
                frames[method] = variant_frame
                specs[method] = {
                    "source": source,
                    "depth": int(depth),
                    "variant": f"rerank_N={depth}",
                }
        records, per_request = evaluate_full_catalog(
            ids,
            judgments,
            frames,
            specs,
            cfg.metrics,
            split=split,
        )
        full_records.extend(records)
        full_per_requests.append(per_request)
        full_ceilings[split] = compute_ceilings(
            ids,
            judgments,
            {source: ref.lists[(split, source)] for source in sources},
            depths,
        )
        full_diags[split] = output_diagnostics(ids, frames)
        boot = build_bootstrap(per_request, specs, split=split)
        full_boot["comparisons"].extend(boot["comparisons"])
        full_boot["cross_comparisons"].extend(boot["cross_comparisons"])

        if ref.judged_pool_enabled:
            baseline_jp = _load_artifact(
                metadata, root, f"baseline_judged_pool_{split}.parquet"
            )
            variants_jp = _load_artifact(
                metadata, root, f"reranked_judged_pool_{split}.parquet"
            )
            jp_variants = {
                depth: variants_jp.filter(pl.col("depth") == depth)
                for depth in depths
            }
            jp_rec, jp_per = evaluate_judged_pool(
                ids,
                judgments,
                baseline_jp,
                jp_variants,
                cfg.metrics,
                split=split,
            )
            jp_records.extend(jp_rec)
            jp_per_requests.append(jp_per)
            jp_frames = {"bm25": baseline_jp}
            for depth in depths:
                jp_frames[f"bm25:N={depth}"] = jp_variants[depth]
            jp_diags[split] = output_diagnostics(ids, jp_frames)
            jp_boot.extend(build_judged_pool_bootstrap(jp_per, split=split))

    summary_meta = {
        "run_id": metadata.get("run_id"),
        "split_id": metadata.get("split_id"),
        "debug": metadata.get("debug"),
        "sources": sources,
        "depths": depths,
        "splits": _splits(cfg),
        "protocol": FULL_PROTOCOL,
        "test_used": False,
        "validation_previously_used": "validation" in _splits(cfg),
        "note": (
            "Recall/MRR по известным Exact; неразмеченные пары неизвестны; "
            "tail не сравнивается с логитами головы"
        ),
    }
    _write_json(
        root / "full_catalog_summary.json",
        {
            "metadata": summary_meta,
            "records": full_records,
            "ceilings": full_ceilings,
            "output_diagnostics": full_diags,
        },
    )
    _write_json(
        root / "full_catalog_bootstrap.json",
        {"metadata": summary_meta, **full_boot},
    )
    records_table(full_records).write_parquet(root / "full_catalog_table.parquet")
    (
        pl.concat(full_per_requests, how="vertical")
        if full_per_requests
        else pl.DataFrame()
    ).write_parquet(root / "full_catalog_per_request.parquet")

    report_files = [
        "full_catalog_summary.json",
        "full_catalog_bootstrap.json",
        "full_catalog_table.parquet",
        "full_catalog_per_request.parquet",
    ]
    if ref.judged_pool_enabled:
        jp_meta = {
            **summary_meta,
            "protocol": JUDGED_PROTOCOL,
            "note": (
                "BM25 judged_pool из 07b; все размеченные пары; "
                "неизвестные товары не добавляются и не считаются нулевыми"
            ),
        }
        _write_json(
            root / "judged_pool_summary.json",
            {
                "metadata": jp_meta,
                "records": jp_records,
                "output_diagnostics": jp_diags,
            },
        )
        _write_json(
            root / "judged_pool_bootstrap.json",
            {"metadata": jp_meta, "comparisons": jp_boot},
        )
        records_table(jp_records).write_parquet(root / "judged_pool_table.parquet")
        (
            pl.concat(jp_per_requests, how="vertical")
            if jp_per_requests
            else pl.DataFrame()
        ).write_parquet(root / "judged_pool_per_request.parquet")
        report_files += [
            "judged_pool_summary.json",
            "judged_pool_bootstrap.json",
            "judged_pool_table.parquet",
            "judged_pool_per_request.parquet",
        ]

    updated = dict(metadata)
    updated["evaluation_input_checksums"] = ref.input_checksums
    updated["evaluation"] = {
        "protocols": [FULL_PROTOCOL] + ([JUDGED_PROTOCOL] if ref.judged_pool_enabled else []),
        "splits": _splits(cfg),
        "judged_pool_enabled": bool(ref.judged_pool_enabled),
        "validation_previously_used": "validation" in _splits(cfg),
        "test_used": False,
        "report_sha256": {name: _sha256_file(root / name) for name in report_files},
        "library_versions": _base_versions(),
    }
    timings = dict(metadata.get("timings", {}))
    timings["evaluate_sec"] = time.perf_counter() - t0
    updated["timings"] = timings
    _update_peak_memory(updated)
    return updated


def _with_evaluation_records(result: dict, root: Path) -> dict:
    for key, name in (
        ("full_catalog_records", "full_catalog_summary.json"),
        ("judged_pool_records", "judged_pool_summary.json"),
    ):
        path = root / name
        if path.is_file():
            result[key] = _read_json(path)["records"]
    return result


def run_rerank(
    cfg,
    *,
    stage: str = "all",
    output_dir: str | Path | None = None,
    scorer=None,
) -> dict:
    if stage not in RERANK_STAGES:
        raise ValueError(f"rerank stage must be one of {RERANK_STAGES}")
    from main import _validate_rerank

    _validate_rerank(cfg)
    debug = bool(cfg.general.debug)
    root = (
        Path(output_dir)
        if output_dir is not None
        else rerank_output_dir(cfg, debug)
    )
    if stage in ("score", "all"):
        _require_new_root(root)
        staging = _staging_dir(root.parent)
        try:
            metadata = _initial_metadata(cfg)
            OmegaConf.save(cfg, staging / "config.yaml")
            t0 = time.perf_counter()
            metadata = _score_stage(cfg, staging, metadata, scorer=scorer)
            _write_json(staging / "metadata.json", metadata)
            if stage == "all":
                metadata = _rerank_stage(cfg, staging)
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
            f"Нет metadata.json в {root}; сначала выполните score или all"
        )
    metadata = _read_json(root / "metadata.json")
    if metadata.get("run_id") != str(cfg.rerank.run_id):
        raise ValueError("rerank run_id differs from saved run")
    if metadata.get("rerank_config") != _rerank_config_snapshot(cfg):
        raise ValueError(
            "rerank config differs from saved run; use a new run_id for score/all"
        )
    staging = _staging_dir(root.parent)
    try:
        shutil.copytree(root, staging, dirs_exist_ok=True)
        t0 = time.perf_counter()
        if stage == "rerank":
            updated = _rerank_stage(cfg, staging)
            updated["timings"]["rerank_stage_sec"] = time.perf_counter() - t0
        elif stage == "evaluate":
            updated = _evaluate_stage(cfg, staging)
            updated["timings"]["evaluate_stage_sec"] = time.perf_counter() - t0
        else:
            raise ValueError(f"unsupported incremental stage {stage!r}")
        if updated.get("score_input_checksums") != metadata.get("score_input_checksums"):
            raise ValueError("score input checksums changed on replay; use a new run_id")
        if updated.get("hybrid_reference") != metadata.get("hybrid_reference"):
            raise ValueError("hybrid reference changed on replay; use a new run_id")
        old_art = metadata.get("artifact_checksums", {})
        new_art = updated.get("artifact_checksums", {})
        for name, sha in old_art.items():
            if new_art.get(name) != sha:
                raise ValueError(f"{name} checksum changed on replay; use a new run_id")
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
    "CE_MAX_LENGTH",
    "CE_MODEL",
    "CE_REVISION",
    "RERANK_STAGES",
    "rerank_output_dir",
    "run_rerank",
]
