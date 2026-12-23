"""Эксперимент 07a: сравнение признаков v1 и BM25-augmented v2 на WANDS."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
import time
import warnings
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.features import (
    FEATURE_SCHEMAS,
    FEATURE_SCHEMA_VERSION_V2,
    TOKENIZATION_SCHEME,
    add_bm25_score,
    build_features,
    schema_columns,
    schema_version,
)
from src.metrics import evaluate_protocol
from src.ranking import (
    fit_catboost_ranker,
    load_ranker_run,
    predict_loaded_ranker,
    prepare_training_set,
)
from src.retrieval.bm25 import (
    build_index,
    catalog_sha256,
    retrieve,
    score_pairs,
)

KEYS = [REQUEST_ID, ITEM_ID]
REQUEST_COLUMNS = [REQUEST_ID, "query_text"]
CATALOG_TEXT_COLUMNS = [ITEM_ID, "title"]
CANDIDATE_COLUMNS = [REQUEST_ID, ITEM_ID, "source", "source_score", "source_rank"]
JUDGED_SCORE_COLUMNS = [REQUEST_ID, ITEM_ID, "score"]
JUDGMENT_COLUMNS = [REQUEST_ID, ITEM_ID, LABEL]
EXPERIMENT_STAGES = ("all", "rank")


def _mode_name(debug: bool) -> str:
    return "debug" if debug else "full"


def experiment_output_dir(cfg, debug: bool) -> Path:
    exp = cfg.feature_experiment
    return Path(exp.output_root) / _mode_name(debug) / str(exp.run_id)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frame_checksum(frame: pl.DataFrame, columns: list[str]) -> str:
    ordered = frame.select(columns).sort(columns)
    buffer = io.StringIO()
    ordered.write_csv(buffer)
    return hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_checksum(metadata: dict, key: str) -> str:
    value = metadata.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"feature experiment metadata is missing {key}; rerun stage all "
            "in a new output directory"
        )
    return value


def _verify_checksum(
    frame: pl.DataFrame,
    columns: list[str],
    expected: str,
    filename: str,
) -> None:
    if _frame_checksum(frame, columns) != expected:
        raise ValueError(
            f"{filename} checksum mismatch; rerun stage all in a new directory"
        )


def _retrieved_metadata(cfg) -> dict:
    r = cfg.retrieval
    return {
        "name": str(r.name),
        "method": str(r.method),
        "k1": float(r.k1),
        "b": float(r.b),
        "k": int(r.k),
        "tokenization_scheme": TOKENIZATION_SCHEME,
    }


def _model_config(cfg) -> dict:
    m = cfg.model
    return {
        "name": str(m.name),
        "loss_function": str(m.loss_function),
        "iterations": int(m.iterations),
        "depth": int(m.depth),
        "learning_rate": float(m.learning_rate),
        "random_seed": int(m.random_seed),
        "task_type": str(m.task_type),
        "thread_count": int(m.thread_count),
        "drop_constant_train_groups": bool(m.drop_constant_train_groups),
    }


def _metrics_config(cfg) -> dict:
    m = cfg.metrics
    return {
        "ks": [int(k) for k in m.ks],
        "min_label": int(m.min_label),
        "names": [str(x) for x in m.names],
        "protocols": {
            str(p): [str(x) for x in names] for p, names in m.protocols.items()
        },
    }


def _library_versions() -> dict:
    versions = {
        "python": __import__("platform").python_version(),
        "numpy": np.__version__,
        "polars": pl.__version__,
        "bm25s": package_version("bm25s"),
    }
    try:
        import catboost

        versions["catboost"] = catboost.__version__
    except ImportError:
        pass
    return versions


def _staging_dir(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=".staging-", dir=parent))


def _require_new_run(root: Path) -> None:
    if root.is_symlink() or root.exists():
        raise FileExistsError(
            f"Feature experiment output already exists: {root}. "
            "Choose a new run_id for all or use --stage rank."
        )


def _publish_root(staging: Path, root: Path) -> None:
    # Не заменяем каталог пользователя или более ранний эксперимент.
    _require_new_run(root)
    staging.rename(root)


def _publish_updates(staging: Path, root: Path) -> None:
    entries = sorted(
        (p for p in staging.rglob("*") if p.is_file()),
        key=lambda p: (p.relative_to(staging).as_posix() == "metadata.json", p.as_posix()),
    )
    backup = Path(tempfile.mkdtemp(prefix=".rollback-", dir=root))
    changed: list[Path] = []
    try:
        for src in entries:
            rel = src.relative_to(staging)
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            saved = backup / rel
            if (dst.is_symlink() or dst.parent.resolve() != root.resolve() / rel.parent
                    or (dst.exists() and not dst.is_file())):
                raise FileExistsError(f"Unexpected output path: {dst}")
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


def build_features_for_schema(
    version: str,
    keys: pl.DataFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    *,
    bm25_scores: pl.DataFrame | None = None,
    index=None,
) -> pl.DataFrame:
    """Собрать признаки зарегистрированной схемы v1 или v2.

    Для v2 обязателен проверенный bm25_score для всех ключей или BM25Index;
    подстановка нуля в отсутствие источника запрещена.
    """
    if version not in FEATURE_SCHEMAS:
        raise ValueError(f"unknown feature version {version!r}")
    base = build_features(keys, requests, catalog)
    if version == "v1":
        return base
    if bm25_scores is not None:
        scores = bm25_scores
    elif index is not None:
        if index.catalog_sha256 != catalog_sha256(catalog):
            raise ValueError("BM25 index does not match the supplied catalog")
        scores = score_pairs(index, requests, keys)
    else:
        raise ValueError(
            "v2 features require a verified bm25_score table or a BM25 index; "
            "zero substitution is forbidden"
        )
    return add_bm25_score(base, scores)


def _rows_groups(frame: pl.DataFrame) -> tuple[int, int]:
    return frame.height, frame[REQUEST_ID].n_unique()


def _insert_predictions(
    target: pl.DataFrame, predictions: pl.DataFrame, column: str
) -> pl.DataFrame:
    if target.height != predictions.height:
        raise ValueError("prediction count differs from target rows")
    if not target.select(KEYS).sort(KEYS).equals(predictions.select(KEYS).sort(KEYS)):
        raise ValueError("prediction key pairs differ from target key pairs")
    return target.join(
        predictions.rename({"score": column}), on=KEYS, how="inner"
    )


def _evaluate_and_collect(
    cfg,
    protocol: str,
    val_ids: list[str],
    val_judgments: pl.DataFrame,
    predictions: dict[str, pl.DataFrame],
) -> tuple[list[dict], list[pl.DataFrame]]:
    ks = [int(k) for k in cfg.metrics.ks]
    min_label = int(cfg.metrics.min_label)
    metric_names = list(cfg.metrics.protocols.get(protocol, []))
    if not metric_names:
        raise ValueError(f"metrics.protocols.{protocol} must not be empty")
    records: list[dict] = []
    frames: list[pl.DataFrame] = []
    for k in ks:
        for method, preds in predictions.items():
            result = evaluate_protocol(
                protocol,
                val_ids,
                preds,
                val_judgments,
                k=k,
                min_label=min_label,
                metrics=metric_names,
            )
            for metric_res in result.values():
                records.append(
                    {
                        "protocol": protocol,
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
                    metric_res.per_request.select(
                        [REQUEST_ID, "value", "status"]
                    ).with_columns(
                        pl.lit(protocol).alias("protocol"),
                        pl.lit(method).alias("method"),
                        pl.lit(metric_res.metric).alias("metric"),
                        pl.lit(metric_res.k).cast(pl.Int64).alias("k"),
                        pl.lit(metric_res.min_label).cast(pl.Int64).alias("min_label"),
                    )
                )
    return records, frames


def _build_differences(
    per_request: pl.DataFrame, methods: tuple[str, ...] = ("bm25", "v1", "v2")
) -> tuple[pl.DataFrame, dict]:
    rows: list[dict] = []
    summary: dict[str, dict] = {}
    if per_request.height == 0 or not set(methods).issubset(set(per_request["method"])):
        return pl.DataFrame(schema={"request_id": pl.String, "direction_v2_vs_v1": pl.String}), summary
    for (protocol, metric, k), group in per_request.group_by(
        ["protocol", "metric", "k"], maintain_order=True
    ):
        key = f"{protocol}/{metric}@{k}"
        pivots = {}
        for method in methods:
            part = group.filter(pl.col("method") == method).select(
                [REQUEST_ID, pl.col("value").alias(method), pl.col("status").alias(f"status_{method}")]
            )
            pivots[method] = part
        wide = pivots["bm25"]
        for method in methods[1:]:
            wide = wide.join(pivots[method], on=REQUEST_ID, how="full", coalesce=True)
        wide = wide.with_columns(
            (pl.col("v2") - pl.col("v1")).alias("delta_v2_v1"),
            (pl.col("v1") - pl.col("bm25")).alias("delta_v1_bm25"),
        ).with_columns(
            pl.when(
                (pl.col("status_v1") != "scored")
                | (pl.col("status_v2") != "scored")
                | pl.col("delta_v2_v1").is_null()
            )
            .then(pl.lit("excluded"))
            .when(pl.col("delta_v2_v1") > 1e-12)
            .then(pl.lit("improved"))
            .when(pl.col("delta_v2_v1") < -1e-12)
            .then(pl.lit("degraded"))
            .otherwise(pl.lit("unchanged"))
            .alias("direction_v2_vs_v1")
        )
        wide = wide.with_columns(
            pl.lit(protocol).alias("protocol"),
            pl.lit(metric).alias("metric"),
            pl.lit(k).cast(pl.Int64).alias("k"),
        ).select(
            [
                "protocol",
                "metric",
                "k",
                REQUEST_ID,
                "bm25",
                "v1",
                "v2",
                "delta_v2_v1",
                "delta_v1_bm25",
                "status_bm25",
                "status_v1",
                "status_v2",
                "direction_v2_vs_v1",
            ]
        )
        rows.append(wide)
        counts = {row["direction_v2_vs_v1"]: int(row["len"]) for row in wide.group_by("direction_v2_vs_v1").len().to_dicts()}
        summary[key] = {
            "vs": "v2_vs_v1",
            "improved": counts.get("improved", 0),
            "unchanged": counts.get("unchanged", 0),
            "degraded": counts.get("degraded", 0),
            "excluded": counts.get("excluded", 0),
        }
    differences = pl.concat(rows, how="vertical") if rows else pl.DataFrame()
    return differences, summary


def _write_artifact_files(
    directory: Path,
    model,
    feature_names: list[str],
    schema_ver: str,
    cfg,
    metadata: dict,
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "model.cbm"
    model.save_model(str(model_path))
    feature_schema = {
        "feature_names": list(feature_names),
        "tokenization_scheme": TOKENIZATION_SCHEME,
        "feature_schema_version": schema_ver,
    }
    schema_path = directory / "feature_schema.json"
    _write_json(schema_path, feature_schema)
    config_path = directory / "config.yaml"
    OmegaConf.save(cfg, config_path)
    metadata = dict(metadata)
    metadata["feature_names"] = list(feature_names)
    metadata["feature_schema_version"] = schema_ver
    metadata["tokenization_scheme"] = TOKENIZATION_SCHEME
    metadata["artifact_sha256"] = {
        "model.cbm": _sha256_file(model_path),
        "feature_schema.json": _sha256_file(schema_path),
        "config.yaml": _sha256_file(config_path),
    }
    metadata_path = directory / "metadata.json"
    _write_json(metadata_path, metadata)
    return metadata


def _validate_saved_inputs(cfg, metadata: dict, root: Path, *, candidates_only=False) -> dict:
    if metadata.get("source_mode") != cfg.data.get("source_mode", "pinned"):
        raise ValueError("feature experiment source_mode differs from config")
    if bool(metadata.get("debug")) != bool(cfg.general.debug):
        raise ValueError("feature experiment debug mode differs from config")
    if int(metadata.get("split_seed")) != int(cfg.general.seed):
        raise ValueError("feature experiment split seed differs from config")
    if metadata.get("adapter") != str(cfg.data.adapter) or metadata.get("task") != str(
        cfg.data.task
    ):
        raise ValueError("feature experiment adapter/task differs from config")
    if metadata.get("retrieval") != _retrieved_metadata(cfg):
        raise ValueError(
            "retrieval settings differ from saved feature experiment; "
            "rerun stage all in a new directory"
        )
    if metadata.get("model_config") != _model_config(cfg):
        raise ValueError(
            "model settings differ from saved feature experiment; "
            "rerun stage all in a new directory"
        )
    if metadata.get("metrics_config") != _metrics_config(cfg):
        raise ValueError(
            "metrics settings differ from saved feature experiment; "
            "rerun stage all in a new directory"
        )
    versions = [str(v) for v in cfg.feature_experiment.versions]
    if metadata.get("feature_versions") != versions:
        raise ValueError("feature versions differ from saved experiment")
    if int(metadata.get("top_k", -1)) != int(cfg.feature_experiment.top_k):
        raise ValueError("top_k differs from saved feature experiment; rerun stage all")
    if metadata.get("tokenization_scheme") != TOKENIZATION_SCHEME:
        raise ValueError("tokenization scheme differs from saved feature experiment")
    if metadata.get("run_id") != str(cfg.feature_experiment.run_id):
        raise ValueError("run_id differs from saved feature experiment")

    for key in (
        "requests_sha256",
        "catalog_texts_sha256",
        "candidates_sha256",
        "judged_pool_bm25_sha256",
        "validation_judgments_sha256",
    ):
        _require_checksum(metadata, key)
    files = {
        "requests": (root / "requests.parquet", REQUEST_COLUMNS, "requests_sha256"),
        "catalog_texts": (
            root / "catalog_texts.parquet",
            CATALOG_TEXT_COLUMNS,
            "catalog_texts_sha256",
        ),
        "candidates": (root / "candidates.parquet", CANDIDATE_COLUMNS, "candidates_sha256"),
        "judged_pool_bm25_scores": (
            root / "judged_pool_bm25_scores.parquet",
            JUDGED_SCORE_COLUMNS,
            "judged_pool_bm25_sha256",
        ),
        "validation_judgments": (
            root / "validation_judgments.parquet",
            JUDGMENT_COLUMNS,
            "validation_judgments_sha256",
        ),
    }
    if candidates_only:
        files.pop("judged_pool_bm25_scores")
        files.pop("validation_judgments")
    loaded: dict[str, pl.DataFrame] = {}
    for name, (path, cols, key) in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Не хватает файла запуска: {path}")
        frame = pl.read_parquet(path)
        _verify_checksum(frame, cols, metadata[key], path.name)
        loaded[name] = frame
    if catalog_sha256(loaded["catalog_texts"]) != metadata.get("catalog_sha256"):
        raise ValueError("catalog checksum mismatch in saved feature experiment")
    return loaded


def _load_and_check_versions(cfg, metadata: dict, root: Path) -> dict:
    versions = [str(v) for v in cfg.feature_experiment.versions]
    loaded = {}
    manifest = metadata.get("artifact_manifest")
    if manifest is None:
        if metadata.get("format_version") is not None:
            raise ValueError("Missing feature experiment artifact manifest")
        warnings.warn("Legacy feature run without root artifact hashes. "
                      "Rebuild with a fresh run_id for strict verification.", RuntimeWarning)
    for version in versions:
        artifact_dir = root / version
        if not (artifact_dir / "metadata.json").exists():
            raise FileNotFoundError(f"Нет артефакта версии {version}: {artifact_dir}")
        if manifest is not None:
            expected = manifest.get(version)
            if not expected or expected.get("metadata_sha256") != _sha256_file(artifact_dir / "metadata.json"):
                raise ValueError(f"artifact {version} metadata differs from run manifest")
        ranker = load_ranker_run(artifact_dir)
        expected_ver = schema_version(version)
        if ranker.feature_schema_version != expected_ver:
            raise ValueError(
                f"artifact {version} has schema {ranker.feature_schema_version!r}, "
                f"expected {expected_ver!r}"
            )
        if tuple(ranker.feature_names) != schema_columns(version):
            raise ValueError(f"artifact {version} feature names mismatch schema")
        if ranker.tokenization_scheme != TOKENIZATION_SCHEME:
            raise ValueError(f"artifact {version} tokenization scheme mismatch")
        am = ranker.metadata
        if manifest is not None and am.get("artifact_sha256") != expected.get("files"):
            raise ValueError(f"artifact {version} checksums differ from run manifest")
        if am.get("feature_version") != version:
            raise ValueError(f"artifact {version} version mismatch")
        for field in ("run_id", "model_config", "source_mode", "raw_fingerprint",
                      "retrieval", "requests_sha256", "catalog_texts_sha256",
                      "candidates_sha256", "validation_judgments_sha256", "judged_pool_bm25_sha256"):
            if am.get(field) != metadata.get(field):
                raise ValueError(f"artifact {version} {field} mismatch")
        if ranker.config.get("data", {}).get("split") != OmegaConf.to_container(cfg.data.split, resolve=True):
            raise ValueError(f"artifact {version} split configuration mismatch")
        if am.get("split_id") != metadata.get("split_id") or bool(
            am.get("debug")
        ) != bool(metadata.get("debug")):
            raise ValueError(f"artifact {version} split/debug mismatch with run")
        if am.get("catalog_sha256") != metadata.get("catalog_sha256"):
            raise ValueError(f"artifact {version} catalog checksum mismatch")
        if version == "v2":
            if am.get("bm25") != _retrieved_metadata(cfg):
                raise ValueError("artifact v2 BM25 settings differ from saved run")
        loaded[version] = ranker
    return loaded


def predict_saved_candidates(cfg, output_dir: str | Path | None = None) -> dict[str, pl.DataFrame]:
    """Прогнозы по сохранённым кандидатам без разметки, индекса и записи отчёта."""
    root = Path(output_dir) if output_dir is not None else experiment_output_dir(cfg, cfg.general.debug)
    metadata = _read_json(root / "metadata.json")
    frames = _validate_saved_inputs(cfg, metadata, root, candidates_only=True)
    models = _load_and_check_versions(cfg, metadata, root)
    candidates = frames["candidates"]
    base = build_features(candidates.select(KEYS), frames["requests"], frames["catalog_texts"])
    scores = candidates.select(*KEYS, pl.col("source_score").alias("score"))
    return {
        version: predict_loaded_ranker(model, base if version == "v1" else add_bm25_score(base, scores))
        for version, model in models.items()
    }


def _prepare_features_for_all(
    versions: list[str],
    requests: pl.DataFrame,
    catalog_texts: pl.DataFrame,
    judged_keys: pl.DataFrame,
    judged_bm25: pl.DataFrame,
    candidate_keys: pl.DataFrame,
    candidates: pl.DataFrame,
) -> dict:
    base_judged = build_features(judged_keys, requests, catalog_texts)
    base_candidates = build_features(candidate_keys, requests, catalog_texts)
    candidate_bm25 = candidates.select(
        [*KEYS, pl.col("source_score").alias("score")]
    )
    features = {}
    for version in versions:
        if version == "v1":
            features[version] = {
                "judged": base_judged,
                "candidates": base_candidates,
            }
        elif version == "v2":
            features[version] = {
                "judged": add_bm25_score(base_judged, judged_bm25),
                "candidates": add_bm25_score(base_candidates, candidate_bm25),
            }
        else:
            raise ValueError(f"unknown feature version {version!r}")
    return features


def _compute_predictions_and_reports(
    cfg,
    root: Path,
    metadata: dict,
    loaded_versions: dict,
    frames: dict,
) -> dict:
    requests = frames["requests"]
    candidates = frames["candidates"]
    judged_bm25 = frames["judged_pool_bm25_scores"]
    val_judgments = frames["validation_judgments"]
    val_ids = sorted(requests[REQUEST_ID].to_list())
    versions = [str(v) for v in cfg.feature_experiment.versions]
    features = _prepare_features_for_all(
        versions,
        requests,
        frames["catalog_texts"],
        val_judgments.select(KEYS),
        judged_bm25,
        candidates.select(KEYS),
        candidates,
    )

    version_predictions = {}
    for version in versions:
        ranker = loaded_versions[version]
        judged_preds = predict_loaded_ranker(ranker, features[version]["judged"])
        candidate_preds = predict_loaded_ranker(ranker, features[version]["candidates"])
        version_predictions[version] = {
            "judged": judged_preds,
            "candidates": candidate_preds,
        }
        _insert_predictions(
            judged_bm25, judged_preds, f"score_{version}"
        )
        _insert_predictions(candidates, candidate_preds, f"score_{version}")

    judged_predictions = {"bm25": judged_bm25.select(JUDGED_SCORE_COLUMNS)}
    for version in versions:
        judged_predictions[version] = version_predictions[version]["judged"]
    full_predictions = {
        "bm25": candidates.select(
            [REQUEST_ID, ITEM_ID, pl.col("source_score").alias("score")]
        )
    }
    for version in versions:
        full_predictions[version] = version_predictions[version]["candidates"]

    judged_records, judged_frames = _evaluate_and_collect(
        cfg, "judged_pool", val_ids, val_judgments, judged_predictions
    )
    full_records, full_frames = _evaluate_and_collect(
        cfg, "full_catalog", val_ids, val_judgments, full_predictions
    )
    judged_per_request = pl.concat(judged_frames, how="vertical")
    full_per_request = pl.concat(full_frames, how="vertical")
    per_request = pl.concat([judged_per_request, full_per_request], how="vertical")
    differences, diff_summary = _build_differences(per_request)
    all_records = [*judged_records, *full_records]
    return {
        "val_ids": val_ids,
        "predictions": version_predictions,
        "judged_records": judged_records,
        "full_records": full_records,
        "judged_per_request": judged_per_request,
        "full_per_request": full_per_request,
        "differences": differences,
        "diff_summary": diff_summary,
        "records": all_records,
    }


def _write_reports(cfg, staging: Path, metadata: dict, result: dict) -> None:
    jp_dir = staging / "judged_pool"
    fc_dir = staging / "full_catalog"
    jp_dir.mkdir(parents=True, exist_ok=True)
    fc_dir.mkdir(parents=True, exist_ok=True)
    report_meta = {
        "run_id": metadata.get("run_id"),
        "split_id": metadata.get("split_id"),
        "debug": metadata.get("debug"),
        "versions": [str(v) for v in cfg.feature_experiment.versions],
        "min_label": int(cfg.metrics.min_label),
    }
    _write_json(
        jp_dir / "summary.json",
        {
            "protocol": "judged_pool",
            "split": "validation",
            "metadata": report_meta,
            "records": result["judged_records"],
        },
    )
    result["judged_per_request"].write_parquet(jp_dir / "per_request.parquet")
    _write_json(
        fc_dir / "summary.json",
        {
            "protocol": "full_catalog",
            "split": "validation",
            "metadata": report_meta,
            "records": result["full_records"],
        },
    )
    result["full_per_request"].write_parquet(fc_dir / "per_request.parquet")
    result["differences"].write_parquet(staging / "differences_per_request.parquet")
    comparison = {
        "metadata": {
            **report_meta,
            "feature_versions": metadata.get("feature_versions"),
            "feature_schemas": {
                v: {
                    "version": schema_version(v),
                    "columns": list(schema_columns(v)),
                }
                for v in cfg.feature_experiment.versions
            },
            "catalog_sha256": metadata.get("catalog_sha256"),
            "retrieval": metadata.get("retrieval"),
        },
        "records": result["records"],
        "differences": result["diff_summary"],
    }
    _write_json(staging / "comparison_summary.json", comparison)


def _save_predictions(staging: Path, version: str, predictions: dict) -> None:
    version_dir = staging / version
    version_dir.mkdir(parents=True, exist_ok=True)
    predictions["judged"].write_parquet(
        version_dir / "predictions_judged_pool.parquet"
    )
    predictions["candidates"].write_parquet(
        version_dir / "predictions_candidates.parquet"
    )


def run_feature_experiment(
    cfg,
    prepared=None,
    *,
    stage: str = "all",
    output_dir: str | Path | None = None,
) -> dict:
    """Запуск 07a: stage all обучает v1/v2 и сравнивает; stage rank повторяет
    прогнозы/отчёт по сохранённым кандидатам, текстам, баллам и моделям."""
    if stage not in EXPERIMENT_STAGES:
        raise ValueError(
            f"feature experiment stage must be one of {EXPERIMENT_STAGES}, got {stage!r}"
        )
    from main import _check_prepared_consistency, _validate_feature_experiment

    _validate_feature_experiment(cfg)
    debug = bool(cfg.general.debug)
    root = (
        Path(output_dir)
        if output_dir is not None
        else experiment_output_dir(cfg, debug)
    )
    versions = [str(v) for v in cfg.feature_experiment.versions]

    if stage == "rank":
        if not (root / "metadata.json").exists():
            raise FileNotFoundError(f"Нет metadata.json для stage rank: {root}")
        metadata = _read_json(root / "metadata.json")
        frames = _validate_saved_inputs(cfg, metadata, root)
        loaded_versions = _load_and_check_versions(cfg, metadata, root)
        staging = _staging_dir(root.parent)
        try:
            t0 = time.perf_counter()
            result = _compute_predictions_and_reports(
                cfg, staging, metadata, loaded_versions, frames
            )
            rank_time = time.perf_counter() - t0
            for version in versions:
                _save_predictions(staging, version, result["predictions"][version])
            _write_reports(cfg, staging, metadata, result)
            updated = dict(metadata)
            timings = dict(updated.get("timings", {}))
            timings["rank_sec"] = rank_time
            updated["timings"] = timings
            _write_json(staging / "metadata.json", updated)
            _publish_updates(staging, root)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return {
            "output_dir": root,
            "metadata": updated,
            "records": result["records"],
            "differences": result["diff_summary"],
            "stage": stage,
        }

    if prepared is None:
        raise ValueError("stage all requires prepared dataset")
    _require_new_run(root)
    _check_prepared_consistency(cfg, prepared)
    staging = _staging_dir(root.parent)
    try:
        # ----- retrieve + save inputs -----
        t_retrieve = time.perf_counter()
        index = build_index(prepared.dataset.catalog, cfg.retrieval)
        build_index_sec = time.perf_counter() - t_retrieve
        val_ids_all = prepared.request_splits.filter(
            pl.col("split") == "validation"
        )[REQUEST_ID].to_list()
        requests = (
            prepared.dataset.requests.filter(pl.col(REQUEST_ID).is_in(val_ids_all))
            .select(REQUEST_COLUMNS)
            .sort(REQUEST_ID)
        )
        if requests.height != len(val_ids_all):
            raise ValueError("validation requests are not covered by dataset.requests")
        t0 = time.perf_counter()
        candidates = retrieve(index, requests, k=int(cfg.retrieval.k))
        retrieve_sec = time.perf_counter() - t0
        catalog_texts = (
            prepared.dataset.catalog.select(CATALOG_TEXT_COLUMNS).sort(ITEM_ID)
        )
        val_judgments = (
            prepared.judgments.filter(pl.col("split") == "validation")
            .select(JUDGMENT_COLUMNS)
            .sort(KEYS)
        )
        judged_keys = val_judgments.select(KEYS)
        judged_bm25 = score_pairs(index, requests, judged_keys).select(
            JUDGED_SCORE_COLUMNS
        ).sort(KEYS)
        candidate_keys = candidates.select(KEYS)
        cand_pair_scores = score_pairs(index, requests, candidate_keys).select(
            [*KEYS, pl.col("score").alias("pair_score")]
        )
        agreement = candidates.select([*KEYS, "source_score"]).join(
            cand_pair_scores, on=KEYS, how="inner"
        )
        if agreement.height != candidates.height:
            raise ValueError("candidate key pairs are not covered by score_pairs")
        max_diff = float(
            np.max(
                np.abs(
                    agreement["source_score"].cast(pl.Float64).to_numpy()
                    - agreement["pair_score"].cast(pl.Float64).to_numpy()
                )
            )
        ) if agreement.height else 0.0
        if max_diff > 1e-5:
            raise ValueError(
                f"candidate source_score differs from score_pairs: {max_diff}"
            )
        requests.write_parquet(staging / "requests.parquet")
        catalog_texts.write_parquet(staging / "catalog_texts.parquet")
        candidates.write_parquet(staging / "candidates.parquet")
        judged_bm25.write_parquet(staging / "judged_pool_bm25_scores.parquet")
        val_judgments.write_parquet(staging / "validation_judgments.parquet")

        base_metadata = {
            "run_id": str(cfg.feature_experiment.run_id),
            "debug": debug,
            "adapter": str(cfg.data.adapter),
            "task": str(cfg.data.task),
            "split_seed": int(cfg.general.seed),
            "split_id": prepared.split_id,
            "source_mode": prepared.source_mode,
            "raw_fingerprint": prepared.raw_fingerprint,
            "retrieval": _retrieved_metadata(cfg),
            "model_config": _model_config(cfg),
            "metrics_config": _metrics_config(cfg),
            "feature_versions": versions,
            "top_k": int(cfg.feature_experiment.top_k),
            "tokenization_scheme": TOKENIZATION_SCHEME,
            "catalog_rows": prepared.dataset.catalog.height,
            "catalog_sha256": catalog_sha256(prepared.dataset.catalog),
            "catalog_texts_rows": catalog_texts.height,
            "catalog_texts_sha256": _frame_checksum(
                catalog_texts, CATALOG_TEXT_COLUMNS
            ),
            "requests_rows": requests.height,
            "requests_sha256": _frame_checksum(requests, REQUEST_COLUMNS),
            "candidates_rows": candidates.height,
            "candidates_sha256": _frame_checksum(candidates, CANDIDATE_COLUMNS),
            "judged_pool_bm25_rows": judged_bm25.height,
            "judged_pool_bm25_sha256": _frame_checksum(
                judged_bm25, JUDGED_SCORE_COLUMNS
            ),
            "validation_judgments_rows": val_judgments.height,
            "validation_judgments_sha256": _frame_checksum(
                val_judgments, JUDGMENT_COLUMNS
            ),
            "source_score_score_pairs_max_abs_diff": max_diff,
            "library_versions": _library_versions(),
            "timings": {
                "build_index_sec": build_index_sec,
                "retrieve_sec": retrieve_sec,
            },
        }

        # ----- train v1 and v2 -----
        train_frame = (
            prepared.judgments.filter(pl.col("split") == "train")
            .select(JUDGMENT_COLUMNS)
            .sort(KEYS)
        )
        train_keys = train_frame.select(KEYS)
        base_train_features = build_features(
            train_keys, prepared.dataset.requests, prepared.dataset.catalog
        )
        train_bm25 = score_pairs(index, prepared.dataset.requests, train_keys).select(
            JUDGED_SCORE_COLUMNS
        ).sort(KEYS)
        training_stats_all = {}
        artifact_manifest = {}
        loaded_versions = {}
        for version in versions:
            cols = list(schema_columns(version))
            if version == "v1":
                train_features = base_train_features
            elif version == "v2":
                train_features = add_bm25_score(base_train_features, train_bm25)
            else:
                raise ValueError(f"unknown feature version {version!r}")
            t_train = time.perf_counter()
            training_set = prepare_training_set(
                train_features,
                train_frame,
                feature_names=cols,
                drop_constant_groups=bool(cfg.model.drop_constant_train_groups),
            )
            model = fit_catboost_ranker(training_set, cfg.model)
            train_sec = time.perf_counter() - t_train
            version_metadata = {
                **base_metadata,
                "feature_version": version,
                "run_id": str(cfg.feature_experiment.run_id),
                "model_name": str(cfg.model.name),
                "loss_function": str(cfg.model.loss_function),
                "random_seed": int(cfg.model.random_seed),
                "bm25": _retrieved_metadata(cfg),
                "training_stats": {
                    "rows_before": training_set.rows_before,
                    "rows_after": training_set.rows_after,
                    "groups_before": training_set.groups_before,
                    "groups_after": training_set.groups_after,
                    "feature_names": cols,
                    "feature_count": len(cols),
                    "validation_judged_rows": judged_bm25.height,
                    "candidate_rows": candidates.height,
                    "train_sec": train_sec,
                },
            }
            version_dir = staging / version
            version_metadata = _write_artifact_files(
                version_dir, model, cols, schema_version(version), cfg, version_metadata
            )
            artifact_manifest[version] = {
                "metadata_sha256": _sha256_file(version_dir / "metadata.json"),
                "files": version_metadata["artifact_sha256"],
            }
            loaded_versions[version] = load_ranker_run(version_dir)
            training_stats_all[version] = version_metadata["training_stats"]

        frames = {
            "requests": requests,
            "catalog_texts": catalog_texts,
            "candidates": candidates,
            "judged_pool_bm25_scores": judged_bm25,
            "validation_judgments": val_judgments,
        }
        t_rank = time.perf_counter()
        result = _compute_predictions_and_reports(
            cfg, staging, base_metadata, loaded_versions, frames
        )
        rank_sec = time.perf_counter() - t_rank
        for version in versions:
            _save_predictions(staging, version, result["predictions"][version])
        _write_reports(cfg, staging, base_metadata, result)
        final_metadata = dict(base_metadata)
        timings = dict(final_metadata["timings"])
        timings["rank_sec"] = rank_sec
        final_metadata["timings"] = timings
        final_metadata["format_version"] = 2
        final_metadata["artifact_manifest"] = artifact_manifest
        final_metadata["training_stats"] = training_stats_all
        matrix_sizes = {
            "train_raw_v1": [
                int(base_train_features.height),
                len(schema_columns("v1")),
            ],
            "validation_judged_v1": [
                int(judged_bm25.height),
                len(schema_columns("v1")),
            ],
            "candidates_v1": [int(candidates.height), len(schema_columns("v1"))],
        }
        for version in versions:
            stats = training_stats_all[version]
            matrix_sizes[f"train_{version}_after_filter"] = [
                int(stats["rows_after"]),
                len(schema_columns(version)),
            ]
            matrix_sizes[f"validation_judged_{version}"] = [
                int(judged_bm25.height),
                len(schema_columns(version)),
            ]
            matrix_sizes[f"candidates_{version}"] = [
                int(candidates.height),
                len(schema_columns(version)),
            ]
        final_metadata["matrix_sizes"] = matrix_sizes
        _write_json(staging / "metadata.json", final_metadata)
        _publish_root(staging, root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "output_dir": root,
        "metadata": final_metadata,
        "records": result["records"],
        "differences": result["diff_summary"],
        "stage": stage,
    }
