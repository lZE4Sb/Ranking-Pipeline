"""Оркестрация этапа 10: apply -> evaluate для политик выдачи."""

from __future__ import annotations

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
from src.policies.evaluation import (
    build_policy_bootstrap,
    combine_summaries,
    evaluate_diversity,
    evaluate_relevance,
    records_table,
)
from src.policies.inputs import (
    VerifiedPolicyInputs,
    load_policy_inputs,
    parse_source_specs,
    parse_splits,
)
from src.policies.policy import (
    apply_diversity_policy,
    parse_restrictions,
)

POLICY_STAGES = ("apply", "evaluate", "all")
LIST_COLUMNS = [
    "split",
    "source",
    "policy",
    REQUEST_ID,
    ITEM_ID,
    "source_rank",
    "final_rank",
    "origin",
    "action",
    "reason",
    "backfilled",
]
LOG_COLUMNS = [
    "split",
    "source",
    "policy",
    REQUEST_ID,
    ITEM_ID,
    "source_rank",
    "final_rank",
    "origin",
    "action",
    "reason",
]


def _mode_name(debug: bool) -> str:
    return "debug" if debug else "full"


def policies_output_dir(cfg, debug: bool) -> Path:
    return Path(cfg.policies.output_root) / _mode_name(debug) / str(cfg.policies.run_id)


def _diversity_settings(cfg) -> dict:
    d = cfg.policies.get("diversity", {})
    title = d.get("title_cap", {})
    cls = d.get("class_cap", {})
    mmr = d.get("mmr", {})
    return {
        "title_cap": {
            "enabled": bool(title.get("enabled", False)),
            "max_per_title": int(title.get("max_per_title", 1)),
        },
        "class_cap": {
            "enabled": bool(cls.get("enabled", False)),
            "max_per_class": int(cls.get("max_per_class", 3)),
        },
        "mmr": {
            "enabled": bool(mmr.get("enabled", False)),
            "lambda": float(mmr.get("lambda", 0.5)),
        },
    }


def _restrictions_snapshot(cfg) -> dict:
    r = cfg.policies.get("restrictions", {})
    avail = r.get("availability", {})
    forb = r.get("forbidden_pairs", {})
    source = r.get("source_item_exclusion", {})
    history = r.get("history", {})
    hist_out = {}
    for event_type, rule in history.items():
        hist_out[str(event_type)] = {
            "mode": str(rule.get("mode", "allow")),
            "window": rule.get("window"),
        }
    return {
        "availability": {
            "enabled": bool(avail.get("enabled", False)),
            "on_missing": str(avail.get("on_missing", "exclude")),
        },
        "forbidden_pairs": {"enabled": bool(forb.get("enabled", False))},
        "source_item_exclusion": {"enabled": bool(source.get("enabled", False))},
        "history": hist_out,
    }


def _policy_params(cfg) -> dict:
    return {
        "rerank_run": str(cfg.policies.rerank_run),
        "catalog_path": str(cfg.policies.catalog_path),
        "splits": parse_splits(cfg),
        "sources": parse_source_specs(cfg),
        "head_size": int(cfg.policies.head_size),
        "top_k": int(cfg.policies.top_k),
        "diversity": _diversity_settings(cfg),
        "restrictions": _restrictions_snapshot(cfg),
    }


def _policies_config_snapshot(cfg) -> dict:
    return {
        "seed": int(cfg.general.seed),
        "debug": bool(cfg.general.debug),
        "data": {
            k: v
            for k, v in OmegaConf.to_container(cfg.data, resolve=True).items()
            if k not in {"raw_dir", "processed_dir"}
        },
        "metrics": OmegaConf.to_container(cfg.metrics, resolve=True),
        "policies": _policy_params(cfg),
    }


def _enabled_policies(cfg) -> list[str]:
    d = _diversity_settings(cfg)
    out = ["control"]
    if d["title_cap"]["enabled"]:
        out.append("title_cap")
    if d["class_cap"]["enabled"]:
        out.append("class_cap")
    if d["mmr"]["enabled"]:
        out.append("mmr")
    return out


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


def _empty_lists() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "split": pl.String,
            "source": pl.String,
            "policy": pl.String,
            REQUEST_ID: pl.String,
            ITEM_ID: pl.String,
            "source_rank": pl.Int64,
            "final_rank": pl.Int64,
            "origin": pl.String,
            "action": pl.String,
            "reason": pl.String,
            "backfilled": pl.Boolean,
        }
    )


def _empty_logs() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "split": pl.String,
            "source": pl.String,
            "policy": pl.String,
            REQUEST_ID: pl.String,
            ITEM_ID: pl.String,
            "source_rank": pl.Int64,
            "final_rank": pl.Int64,
            "origin": pl.String,
            "action": pl.String,
            "reason": pl.String,
        }
    )


def _restrictions_disabled(cfg) -> bool:
    r = parse_restrictions(cfg.policies.get("restrictions", {}))
    return (
        not r.availability_enabled
        and not r.forbidden_pairs_enabled
        and not r.source_item_exclusion_enabled
        and all(mode == "allow" for _, mode, _ in r.history_rules)
    )


def _validate_lists(
    lists: pl.DataFrame,
    *,
    splits: list[str],
    source_specs: list[dict],
    policy_names: list[str],
    top_k: int,
    ref: VerifiedPolicyInputs,
    restrictions_disabled: bool,
) -> None:
    expected_cols = set(LIST_COLUMNS)
    if not expected_cols.issubset(set(lists.columns)):
        raise ValueError("saved lists missing required columns")
    if "label" in lists.columns:
        raise ValueError("policy lists must not contain labels")
    if lists.height:
        if lists.select(["split", "source", "policy", REQUEST_ID, ITEM_ID]).n_unique() != lists.height:
            raise ValueError("policy lists contain duplicate keys")
    allowed_pairs = {(s["name"], split) for split in splits for s in source_specs}
    if lists.height:
        actual = set(zip(lists["split"].to_list(), lists["source"].to_list()))
        if not actual.issubset({(split, name) for name, split in allowed_pairs}):
            raise ValueError("policy lists contain unexpected split/source")
    for split in splits:
        ids = ref.request_ids[split]
        for spec in source_specs:
            source = spec["name"]
            source_frame = ref.source_lists[(split, source)]
            source_order: dict[str, list[tuple[str, int]]] = {}
            for rid, iid, rank in source_frame.select(
                [REQUEST_ID, ITEM_ID, "source_rank"]
            ).iter_rows():
                source_order.setdefault(str(rid), []).append((str(iid), int(rank)))
            for rid in source_order:
                source_order[rid].sort(key=lambda item: item[1])
            for policy in policy_names:
                frame = lists.filter(
                    (pl.col("split") == split)
                    & (pl.col("source") == source)
                    & (pl.col("policy") == policy)
                )
                if set(frame[REQUEST_ID].to_list()) - set(ids):
                    raise ValueError("policy lists contain unknown request ids")
                for (rid,), group in frame.group_by(REQUEST_ID):
                    ordered = group.sort("final_rank")
                    if ordered["final_rank"].to_list() != list(range(1, ordered.height + 1)):
                        raise ValueError(f"non-contiguous final_rank for {split}/{source}/{policy}/{rid}")
                    if ordered.height > top_k:
                        raise ValueError("policy output exceeds top_k")
                    if ordered[ITEM_ID].n_unique() != ordered.height:
                        raise ValueError("duplicate items in policy output")
                    if ordered["source_rank"].is_duplicated().any():
                        raise ValueError("duplicate source_rank in policy output")
                if policy == "control" and restrictions_disabled:
                    for rid in ids:
                        orig = source_order.get(rid, [])
                        expected_ids = [iid for iid, _ in orig[:top_k]]
                        expected_ranks = [rank for _, rank in orig[:top_k]]
                        got = frame.filter(pl.col(REQUEST_ID) == rid).sort("final_rank")
                        if got[ITEM_ID].to_list() != expected_ids:
                            raise ValueError(
                                f"control differs from source top_k IDs for {split}/{source}/{rid}"
                            )
                        if got["source_rank"].to_list() != expected_ranks:
                            raise ValueError(
                                f"control differs from source positions for {split}/{source}/{rid}"
                            )
                        if got["final_rank"].to_list() != list(range(1, len(expected_ids) + 1)):
                            raise ValueError("control final ranks differ")


def _apply_stage(cfg, root: Path, metadata: dict) -> dict:
    t0 = time.perf_counter()
    ref = load_policy_inputs(cfg, include_judgments=False, load_vectors=True)
    params = _policy_params(cfg)
    policies = _enabled_policies(cfg)
    restrictions = parse_restrictions(cfg.policies.get("restrictions", {}))
    top_k = int(cfg.policies.top_k)
    head_size = int(cfg.policies.head_size)
    diversity = _diversity_settings(cfg)
    all_lists = []
    all_logs = []
    selection_timings: dict[str, float] = {}
    for split in params["splits"]:
        ids = ref.request_ids[split]
        for spec in params["sources"]:
            source_name = spec["name"]
            source_frame = ref.source_lists[(split, source_name)]
            grouped = {
                rid: source_frame.filter(pl.col(REQUEST_ID) == rid).sort("source_rank")
                for rid in ids
            }
            for policy in policies:
                start = time.perf_counter()
                for rid in ids:
                    frame = grouped[rid]
                    candidates = (
                        frame.select([ITEM_ID, "source_rank"]) if frame.height else []
                    )
                    outcome = apply_diversity_policy(
                        rid,
                        candidates,
                        policy=policy,
                        restrictions=restrictions,
                        context=None,
                        top_k=top_k,
                        head_limit=head_size,
                        titles=ref.titles if policy == "title_cap" else None,
                        classes=ref.classes if policy == "class_cap" else None,
                        vectors=ref.vectors if policy == "mmr" else None,
                        mmr_lambda=diversity["mmr"]["lambda"],
                        max_per_title=diversity["title_cap"]["max_per_title"],
                        max_per_class=diversity["class_cap"]["max_per_class"],
                    )
                    if outcome.hard_violations:
                        raise ValueError(
                            f"hard restriction violation in {split}/{source_name}/{policy}/{rid}"
                        )
                    for row in outcome.selected:
                        all_lists.append(
                            {
                                "split": split,
                                "source": source_name,
                                "policy": policy,
                                **row,
                            }
                        )
                    for row in outcome.log:
                        all_logs.append(
                            {
                                "split": split,
                                "source": source_name,
                                "policy": policy,
                                **row,
                            }
                        )
                selection_timings[f"{split}/{source_name}/{policy}"] = (
                    time.perf_counter() - start
                )
    lists = (
        pl.DataFrame(all_lists, orient="row").select(LIST_COLUMNS).sort(
            ["split", "source", "policy", REQUEST_ID, "final_rank"]
        )
        if all_lists
        else _empty_lists()
    )
    reasons = (
        pl.DataFrame(all_logs, orient="row").select(LOG_COLUMNS).sort(
            ["split", "source", "policy", REQUEST_ID, "source_rank", "action", "reason"]
        )
        if all_logs
        else _empty_logs()
    )
    _validate_lists(
        lists,
        splits=params["splits"],
        source_specs=params["sources"],
        policy_names=policies,
        top_k=top_k,
        ref=ref,
        restrictions_disabled=_restrictions_disabled(cfg),
    )
    checksums = {}
    for split in params["splits"]:
        lpath = root / f"lists_{split}.parquet"
        rpath = root / f"reasons_{split}.parquet"
        lists.filter(pl.col("split") == split).write_parquet(lpath)
        reasons.filter(pl.col("split") == split).write_parquet(rpath)
        checksums[f"lists_{split}.parquet"] = _sha256_file(lpath)
        checksums[f"reasons_{split}.parquet"] = _sha256_file(rpath)
    metadata = dict(metadata)
    metadata.update(
        {
            "run_id": str(cfg.policies.run_id),
            "debug": bool(cfg.general.debug),
            "format_version": 1,
            "adapter": "policies",
            "split_id": ref.rerank_metadata.get("split_id"),
            "test_used": False,
            "source_run_id": (
                None
                if cfg.policies.get("source_run_id") is None
                else str(cfg.policies.source_run_id)
            ),
            "policies_config": _policies_config_snapshot(cfg),
            "rerank_reference": {
                "rerank_run": str(ref.rerank_dir),
                "metadata_stable_sha256": ref.rerank_metadata_stable_sha256,
                "run_id": ref.rerank_metadata.get("run_id"),
                "split_id": ref.rerank_metadata.get("split_id"),
                "debug": ref.rerank_metadata.get("debug"),
                "hybrid_run": ref.rerank_metadata.get("hybrid_reference", {}).get(
                    "hybrid_run"
                ),
                "hybrid_metadata_sha256": ref.rerank_metadata.get(
                    "hybrid_reference", {}
                ).get("metadata_sha256"),
            },
            "reference_08": {
                "source_mode": ref.source_mode,
                "raw_fingerprint": ref.raw_fingerprint,
            },
            "catalog": {
                "path": str(cfg.policies.catalog_path),
                "n_items": ref.catalog_size,
                "missing_class_items": ref.missing_class_items,
                "duplicate_title_items": ref.duplicate_title_items,
                "product_class_sha256": ref.catalog_product_class_sha256,
            },
            "vectors": ref.vectors_info,
            "apply_policies": policies,
            "apply_input_checksums": ref.input_checksums,
            "artifact_checksums": checksums,
            "timings": {
                "inputs_sec": ref.timings.get("inputs_sec"),
                "vectors_load_sec": ref.timings.get("vectors_load", {}).get("total_sec"),
                "vectors_load_detail": ref.timings.get("vectors_load"),
                "apply_sec": time.perf_counter() - t0,
                "selection_sec": selection_timings,
            },
            "library_versions": _library_versions(),
            "code_version": _code_version(),
            "peak_memory_bytes": _peak_memory_bytes(),
        }
    )
    return metadata


def _load_saved_lists(metadata: dict, root: Path, split: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    results = []
    for prefix in ("lists", "reasons"):
        name = f"{prefix}_{split}.parquet"
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing saved policy artifact: {path}")
        expected = metadata.get("artifact_checksums", {}).get(name)
        if not expected or _sha256_file(path) != expected:
            raise ValueError(f"{name} checksum mismatch")
        results.append(pl.read_parquet(path))
    return results[0], results[1]


def _summary_table(rows: list[dict]) -> pl.DataFrame:
    out = []
    for row in rows:
        flat = {}
        for key, value in row.items():
            if key.startswith("exclusions_"):
                import json

                flat[key + "_json"] = json.dumps(value, ensure_ascii=False)
            elif key.startswith("diagnostics_"):
                import json

                flat[key + "_json"] = json.dumps(value, ensure_ascii=False)
            elif isinstance(value, (dict, list)):
                continue
            else:
                flat[key] = value
        out.append(flat)
    return pl.DataFrame(out) if out else pl.DataFrame()


def _evaluate_stage(cfg, root: Path) -> dict:
    t0 = time.perf_counter()
    metadata = _read_json(root / "metadata.json")
    ref = load_policy_inputs(cfg, include_judgments=True, load_vectors=True)
    if ref.rerank_metadata_stable_sha256 != metadata["rerank_reference"]["metadata_stable_sha256"]:
        raise ValueError("rerank metadata changed; use a new run_id")
    for key, value in metadata.get("apply_input_checksums", {}).items():
        if ref.input_checksums.get(key) != value:
            raise ValueError(f"input checksum changed: {key}")
    if metadata.get("evaluation_input_checksums") is not None:
        if metadata["evaluation_input_checksums"] != ref.input_checksums:
            raise ValueError("evaluation inputs changed; use a new run_id")
    params = _policy_params(cfg)
    policies = _enabled_policies(cfg)
    if policies != metadata.get("apply_policies"):
        raise ValueError("enabled policies differ from applied run")
    if ref.rerank_dir != Path(metadata["rerank_reference"]["rerank_run"]):
        raise ValueError("rerank reference changed; use a new run_id")
    if ref.catalog_product_class_sha256 != metadata["catalog"]["product_class_sha256"]:
        raise ValueError("catalog product_class hash changed; use a new run_id")
    all_records = []
    all_per_request = []
    all_diversity_summary = []
    all_diversity_per_request = []
    all_bootstrap = []
    summary_rows = []
    split_reports = {}
    for split in params["splits"]:
        lists, reasons = _load_saved_lists(metadata, root, split)
        _validate_lists(
            lists,
            splits=[split],
            source_specs=params["sources"],
            policy_names=policies,
            top_k=int(cfg.policies.top_k),
            ref=ref,
            restrictions_disabled=_restrictions_disabled(cfg),
        )
        if lists.filter(pl.col("split") != split).height or reasons.filter(
            pl.col("split") != split
        ).height:
            raise ValueError("saved list split mismatch")
        ids = ref.request_ids[split]
        judgments = ref.judgments[split]
        records, per_request = evaluate_relevance(
            ids, judgments, lists, cfg.metrics, split=split
        )
        div_summary, div_per_request = evaluate_diversity(
            ids,
            lists,
            split=split,
            top_k=int(cfg.policies.top_k),
            titles=ref.titles,
            classes=ref.classes,
            vectors=ref.vectors,
            catalog_size=ref.catalog_size,
            reasons=reasons,
            judgments=judgments,
        )
        if any(row["hard_violations"] for row in div_summary):
            raise ValueError("hard restriction violations must be zero")
        bootstrap = build_policy_bootstrap(per_request, split=split)
        summary = combine_summaries(records, div_summary)
        all_records.extend(records)
        all_per_request.append(per_request)
        all_diversity_summary.extend(div_summary)
        all_diversity_per_request.append(div_per_request)
        all_bootstrap.extend(bootstrap)
        summary_rows.extend(summary.values())
        reports = {
            f"metrics_{split}.json": {"metadata": {"split": split}, "records": records},
            f"bootstrap_{split}.json": {"comparisons": bootstrap},
        }
        for name, payload in reports.items():
            _write_json(root / name, payload)
        records_table(records).write_parquet(root / f"metrics_{split}.parquet")
        per_request.write_parquet(root / f"per_request_{split}.parquet")
        div_per_request.write_parquet(root / f"diversity_{split}.parquet")
        split_reports[split] = [
            f"metrics_{split}.json",
            f"metrics_{split}.parquet",
            f"bootstrap_{split}.json",
            f"per_request_{split}.parquet",
            f"diversity_{split}.parquet",
        ]
    summary_meta = {
        "run_id": metadata.get("run_id"),
        "split_id": metadata.get("split_id"),
        "debug": metadata.get("debug"),
        "splits": params["splits"],
        "sources": params["sources"],
        "policies": policies,
        "test_used": False,
        "validation_previously_used": "validation" in params["splits"],
        "note": (
            f"isolated diversity policies on fixed top-{params['head_size']} heads of saved 09 "
            "full_catalog lists; soft quotas; MMR source-order relevance; "
            "unknown product_class excluded from quota and reported separately"
        ),
    }
    invariants = {
        "test_used": False,
        "no_duplicate_items": True,
        "control_matches_source_top_k_ids_and_positions": True,
        "empty_profile_matches_source": policies == ["control"],
        "hard_violations_zero": all(
            row["hard_violations"] == 0 for row in all_diversity_summary
        ),
    }
    _write_json(
        root / "summary.json",
        {
            "metadata": summary_meta,
            "summary": summary_rows,
            "invariants": invariants,
            "catalog": metadata.get("catalog"),
            "reference": metadata.get("rerank_reference"),
        },
    )
    summary_frame = _summary_table(summary_rows)
    summary_frame.write_parquet(root / "summary_table.parquet")
    _write_json(
        root / "bootstrap.json",
        {"metadata": summary_meta, "comparisons": all_bootstrap},
    )
    report_files = ["summary.json", "summary_table.parquet", "bootstrap.json"]
    for files in split_reports.values():
        report_files.extend(files)
    updated = dict(metadata)
    updated["evaluation_input_checksums"] = ref.input_checksums
    updated["evaluation"] = {
        "splits": params["splits"],
        "protocol": "full_catalog",
        "metrics": ["recall", "mrr", "judged"],
        "ild": True,
        "validation_previously_used": "validation" in params["splits"],
        "test_used": False,
        "invariants": invariants,
        "report_sha256": {name: _sha256_file(root / name) for name in report_files},
        "library_versions": _library_versions(),
    }
    timings = dict(metadata.get("timings", {}))
    timings["evaluate_sec"] = time.perf_counter() - t0
    timings["evaluate_inputs_sec"] = ref.timings.get("inputs_sec")
    timings["evaluate_vectors_load_sec"] = ref.timings.get("vectors_load", {}).get(
        "total_sec"
    )
    timings["evaluate_vectors_load_detail"] = ref.timings.get("vectors_load")
    updated["timings"] = timings
    _update_peak_memory(updated)
    return updated


def _with_records(result: dict, root: Path) -> dict:
    summary_path = root / "summary.json"
    if summary_path.is_file():
        summary = _read_json(summary_path)
        result["summary"] = summary.get("summary")
        result["invariants"] = summary.get("invariants")
    return result


def run_policies(cfg, *, stage: str = "all", output_dir: str | Path | None = None) -> dict:
    if stage not in POLICY_STAGES:
        raise ValueError(f"policies stage must be one of {POLICY_STAGES}")
    from main import _validate_policies

    _validate_policies(cfg)
    debug = bool(cfg.general.debug)
    root = (
        Path(output_dir)
        if output_dir is not None
        else policies_output_dir(cfg, debug)
    )
    if stage in ("apply", "all"):
        _require_new_root(root)
        staging = _staging_dir(root.parent)
        try:
            t_all = time.perf_counter()
            OmegaConf.save(cfg, staging / "config.yaml")
            metadata = _apply_stage(cfg, staging, {})
            _write_json(staging / "metadata.json", metadata)
            if stage == "all":
                metadata = _evaluate_stage(cfg, staging)
                metadata["timings"]["all_total_sec"] = time.perf_counter() - t_all
                _write_json(staging / "metadata.json", metadata)
            _require_new_root(root)
            staging.rename(root)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        result = {"output_dir": root, "metadata": metadata, "stage": stage}
        if stage == "all":
            _with_records(result, root)
        return result

    if not (root / "metadata.json").exists():
        raise FileNotFoundError(
            f"Нет metadata.json в {root}; сначала выполните apply или all"
        )
    metadata = _read_json(root / "metadata.json")
    if metadata.get("run_id") != str(cfg.policies.run_id):
        raise ValueError("policies run_id differs from saved run")
    if metadata.get("policies_config") != _policies_config_snapshot(cfg):
        raise ValueError(
            "policies config differs from saved run; use a new run_id for apply/all"
        )
    staging = _staging_dir(root.parent)
    try:
        shutil.copytree(root, staging, dirs_exist_ok=True)
        t0 = time.perf_counter()
        updated = _evaluate_stage(cfg, staging)
        updated["timings"]["evaluate_stage_sec"] = time.perf_counter() - t0
        for key in ("apply_input_checksums", "rerank_reference"):
            if updated.get(key) != metadata.get(key):
                raise ValueError(f"{key} changed on replay; use a new run_id")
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
    _with_records(result, root)
    return result


__all__ = ["POLICY_STAGES", "policies_output_dir", "run_policies"]
