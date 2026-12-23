"""Оркестрация benchmark A (07b): OOF-обучение, отчёт, MLflow и validation-проверка."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from src.benchmark.evaluation import (
    evaluate_benchmark_oof,
    evaluate_predictions,
)
from src.benchmark.inputs import (
    pairlogit_pair_stats,
    prepare_benchmark_inputs,
)
from src.benchmark.models import (
    MODEL_REGISTRY,
    make_model_adapter,
    model_artifact_filename,
    model_params,
    safe_model_name,
)
from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.features import FEATURE_COLUMNS, build_features
from src.ranking import load_ranker_run, predict_loaded_ranker
from src.retrieval.bm25 import catalog_sha256, retrieve, score_pairs

KEYS = [REQUEST_ID, ITEM_ID]
BENCHMARK_STAGES = ("all", "evaluate")
VALIDATION_INPUTS = (
    "metadata.json", "requests.parquet", "judgments.parquet",
    "predictions_judged_pool.parquet", "predictions_full_catalog.parquet",
)


def _mode_name(debug: bool) -> str:
    return "debug" if debug else "full"


def benchmark_output_dir(cfg, debug: bool) -> Path:
    b = cfg.benchmark
    return Path(b.output_root) / _mode_name(debug) / str(b.run_id)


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


def _require_new_root(root: Path) -> None:
    if root.is_symlink() or root.exists():
        raise FileExistsError(
            f"Benchmark output already exists: {root}. Choose a new run_id for all "
            "or use --stage evaluate."
        )


def _staging_dir(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=".staging-", dir=parent))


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


def _library_versions() -> dict:
    names = [
        "numpy",
        "polars",
        "catboost",
        "bm25s",
        "lightgbm",
        "scikit-learn",
        "mlflow",
        "psutil",
    ]
    versions = {"python": __import__("platform").python_version()}
    for name in names:
        try:
            versions[name] = package_version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _benchmark_config_snapshot(cfg) -> dict:
    b = cfg.benchmark
    # Пути к исходным TSV и MLflow не нужны для автономной повторной оценки.
    return {
        "seed": int(cfg.general.seed),
        "data": {key: value for key, value in OmegaConf.to_container(
            cfg.data, resolve=True
        ).items() if key not in {"raw_dir", "processed_dir"}},
        "retrieval": OmegaConf.to_container(cfg.retrieval, resolve=True),
        "metrics": OmegaConf.to_container(cfg.metrics, resolve=True),
        **{key: value for key, value in OmegaConf.to_container(
            b, resolve=True
        ).items() if key not in {"output_root", "mlflow"}},
    }


def _save_stage_all_prep(cfg, prepared, inputs, staging: Path) -> None:
    inputs.requests.write_parquet(staging / "requests.parquet")
    inputs.folds.write_parquet(staging / "folds.parquet")
    inputs.judgments.write_parquet(staging / "judgments.parquet")
    inputs.candidates.write_parquet(staging / "candidates.parquet")


def _predict_frame(keys: pl.DataFrame, scores) -> pl.DataFrame:
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (keys.height,):
        raise ValueError("prediction shape mismatch")
    if not np.isfinite(values).all():
        raise ValueError("model produced non-finite predictions")
    return keys.select(KEYS).with_columns(
        pl.Series("score", values, dtype=pl.Float64)
    ).sort(KEYS)


def _train_oof_models(cfg, inputs, method_order, staging: Path) -> dict:
    details = {}
    for method in method_order:
        safe = safe_model_name(method)
        meth_start = time.perf_counter()
        judged_parts = []
        cand_parts = []
        model_dir = staging / "models" / safe
        spec = MODEL_REGISTRY[method]
        fold_times = {}
        fold_predict_times = {}
        for fold in range(int(cfg.benchmark.folds)):
            valid_ids = sorted(
                rid for rid in inputs.train_ids if int(inputs.fold_map[rid]) == fold
            )
            flag = pl.col(REQUEST_ID).is_in(valid_ids)
            train_frame = inputs.judged_xy.filter(~flag).filter(
                pl.col(LABEL).n_unique().over(REQUEST_ID) > 1
            )
            if train_frame.height == 0:
                raise ValueError(f"fold {fold} has empty training part for {method}")
            adapter = make_model_adapter(method, cfg)
            t0 = time.perf_counter()
            adapter.fit(train_frame, FEATURE_COLUMNS)
            fit_sec = time.perf_counter() - t0
            model_path = model_dir / f"fold_{fold}" / artifact_name(method)
            adapter.save(model_path)

            judged_hold = inputs.judged_features.filter(flag)
            cand_hold = inputs.candidate_features.filter(flag)
            t0 = time.perf_counter()
            judged_scores = adapter.predict(judged_hold, FEATURE_COLUMNS)
            cand_scores = adapter.predict(cand_hold, FEATURE_COLUMNS)
            predict_sec = time.perf_counter() - t0
            judged_parts.append(_predict_frame(judged_hold, judged_scores))
            cand_parts.append(_predict_frame(cand_hold, cand_scores))
            fold_times[f"fold_{fold}"] = fit_sec
            fold_predict_times[f"fold_{fold}"] = predict_sec
        judged_all = pl.concat(judged_parts, how="vertical").sort(KEYS)
        cand_all = pl.concat(cand_parts, how="vertical").sort(KEYS)
        pred_dir = staging / "predictions" / safe
        pred_dir.mkdir(parents=True, exist_ok=True)
        judged_all.write_parquet(pred_dir / "judged_pool.parquet")
        cand_all.write_parquet(pred_dir / "full_catalog.parquet")
        details[method] = {
            "safe_name": safe,
            "judged_pool": judged_all,
            "full_catalog": cand_all,
            "fit_sec_by_fold": fold_times,
            "predict_sec_by_fold": fold_predict_times,
            "fit_sec_total": float(sum(fold_times.values())),
            "predict_sec_total": float(sum(fold_predict_times.values())),
            "wall_sec": time.perf_counter() - meth_start,
            "params": model_params(method, cfg),
            "spec": spec,
        }
    return details


def artifact_name(method: str) -> str:
    return model_artifact_filename(method)


def _save_bm25_predictions(inputs, staging: Path) -> None:
    pdir = staging / "predictions" / "bm25"
    pdir.mkdir(parents=True, exist_ok=True)
    inputs.bm25_judged_predictions.write_parquet(pdir / "judged_pool.parquet")
    inputs.bm25_candidate_predictions.write_parquet(pdir / "full_catalog.parquet")


def _select_best(
    records: list[dict],
    protocol: str,
    metric: str,
    k: int,
    method_order: list[str],
) -> dict:
    oof = [
        row
        for row in records
        if row["scope"] == "oof"
        and row["protocol"] == protocol
        and row["metric"] == metric
        and int(row["k"]) == int(k)
    ]
    values = {row["method"]: row["value"] for row in oof}
    bm25_value = values.get("bm25")
    best_method = None
    best_value = None
    for method in method_order:
        value = values.get(method)
        if value is not None and (best_value is None or value > best_value):
            best_method = method
            best_value = value
    return {
        "protocol": protocol,
        "metric": metric,
        "k": int(k),
        "method": best_method,
        "value": best_value,
        "bm25_value": bm25_value,
        "beat_bm25": bool(
            best_value is not None
            and bm25_value is not None
            and best_value > bm25_value
        ),
        "all_values": values,
    }


def _refit_final_models(
    cfg, inputs, selected_methods: list[str], staging: Path
) -> dict:
    results = {}
    full_train = inputs.judged_xy.filter(
        pl.col(LABEL).n_unique().over(REQUEST_ID) > 1
    )
    for method in selected_methods:
        safe = safe_model_name(method)
        adapter = make_model_adapter(method, cfg)
        t0 = time.perf_counter()
        adapter.fit(full_train, FEATURE_COLUMNS)
        fit_sec = time.perf_counter() - t0
        path = staging / "final_models" / safe / artifact_name(method)
        adapter.save(path)
        results[method] = {
            "safe_name": safe,
            "path": f"final_models/{safe}/{artifact_name(method)}",
            "fit_sec": fit_sec,
            "rows": int(full_train.height),
            "groups": int(full_train[REQUEST_ID].n_unique()),
            "params": model_params(method, cfg),
        }
    return results


def _load_reference(cfg, prepared):
    path = cfg.benchmark.get("validation_reference_artifact")
    if not path:
        return None
    ref = Path(path)
    if not ref.is_dir():
        raise FileNotFoundError(f"validation_reference_artifact not found: {ref}")
    loaded = load_ranker_run(ref)
    if loaded.feature_schema_version != "query_title_overlap_v1":
        raise ValueError("validation reference must use feature schema v1")
    if loaded.model.get_param("loss_function") != "QuerySoftMax":
        raise ValueError("validation reference must use QuerySoftMax")
    expected = {
        "loss_function": "QuerySoftMax",
        "adapter": prepared.adapter, "task": prepared.task, "debug": prepared.debug,
        "split_id": prepared.split_id, "split_seed": prepared.split_seed,
        "source_mode": prepared.source_mode, "raw_fingerprint": prepared.raw_fingerprint,
        "catalog_sha256": catalog_sha256(prepared.dataset.catalog),
    }
    for key, value in expected.items():
        if key not in loaded.metadata or loaded.metadata[key] != value:
            raise ValueError(f"validation reference mismatch: {key}")
    parent = ref.parent / "metadata.json"
    if parent.is_file():
        run = _read_json(parent)
        if "artifact_manifest" in run or "format_version" in run:
            entry = run.get("artifact_manifest", {}).get("v1", {})
            if entry.get("metadata_sha256") != _sha256_file(ref / "metadata.json"):
                raise ValueError("validation reference differs from feature manifest")
    return loaded


def _build_validation_predictions(
    cfg, prepared, inputs, selected_methods: list[str], staging: Path, loaded
) -> dict:
    val_ids = sorted(
        prepared.request_splits.filter(pl.col("split") == "validation")[
            REQUEST_ID
        ].to_list()
    )
    val_requests = (
        prepared.dataset.requests.filter(pl.col(REQUEST_ID).is_in(val_ids))
        .select([REQUEST_ID, "query_text"])
        .sort(REQUEST_ID)
    )
    val_judgments = (
        prepared.judgments.filter(pl.col("split") == "validation")
        .select([REQUEST_ID, ITEM_ID, LABEL])
        .sort(KEYS)
    )
    index = inputs.index
    val_candidates = retrieve(index, val_requests, k=int(cfg.retrieval.k))
    val_cand_keys = val_candidates.select(KEYS)
    val_judged_keys = val_judgments.select(KEYS)
    val_judged_features = build_features(
        val_judged_keys, val_requests, prepared.dataset.catalog
    ).sort(KEYS)
    val_cand_features = build_features(
        val_cand_keys, val_requests, prepared.dataset.catalog
    ).sort(KEYS)
    bm25_judged = score_pairs(index, val_requests, val_judged_keys).select(
        [*KEYS, "score"]
    ).sort(KEYS)
    bm25_candidates = val_candidates.select(
        [*KEYS, pl.col("source_score").alias("score")]
    ).sort(KEYS)

    judged_preds = {"bm25": bm25_judged}
    full_preds = {"bm25": bm25_candidates}
    for method in selected_methods:
        adapter = make_model_adapter(method, cfg).load(
            staging / "final_models" / safe_model_name(method) / artifact_name(method)
        )
        judged_preds[method] = _predict_frame(
            val_judged_features, adapter.predict(val_judged_features, FEATURE_COLUMNS)
        )
        full_preds[method] = _predict_frame(
            val_cand_features, adapter.predict(val_cand_features, FEATURE_COLUMNS)
        )

    reference_note = {"status": "not_configured"}
    reference_path = cfg.benchmark.get("validation_reference_artifact", None)
    if loaded is not None:
        ref_name = "previous_QuerySoftMax"
        judged_preds[ref_name] = predict_loaded_ranker(loaded, val_judged_features)
        full_preds[ref_name] = predict_loaded_ranker(loaded, val_cand_features)
        reference_note = {
            "status": "used",
            "artifact_reference": str(reference_path),
            "artifact_sha256": loaded.metadata.get("artifact_sha256"),
            "method": ref_name,
        }

    predictions = {"judged_pool": judged_preds, "full_catalog": full_preds}
    records, frames = evaluate_predictions(
        val_ids,
        val_judgments,
        predictions,
        cfg.metrics,
        scope="validation_once",
    )
    per_request = pl.concat(frames, how="vertical")
    validation_dir = staging / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    val_requests.write_parquet(validation_dir / "requests.parquet")
    val_judgments.write_parquet(validation_dir / "judgments.parquet")
    # Сохраняем прогнозы для повторной оценки без fit/индекса.
    for protocol, method_preds in predictions.items():
        rows = []
        for method, frame in method_preds.items():
            rows.append(frame.with_columns(pl.lit(method).alias("method")))
        combined = pl.concat(rows, how="vertical")
        combined.write_parquet(validation_dir / f"predictions_{protocol}.parquet")
    metadata = {
        "slice": "validation",
        "previously_used": True,
        "note": (
            "validation ранее использовался для анализа; это не независимая "
            "финальная оценка, test остаётся закрытым"
        ),
        "test_used": False,
        "n_requests": len(val_ids),
        "methods": list(judged_preds.keys()),
        "reference": reference_note,
    }
    _write_json(validation_dir / "metadata.json", metadata)
    return {"records": records, "per_request": per_request, "metadata": metadata}


def _write_benchmark_reports(
    cfg, staging: Path, metadata: dict, oof_result: dict, validation_result: dict | None
) -> None:
    records = oof_result["records"]
    fold_records = oof_result["fold_records"]
    bootstrap = oof_result["bootstrap"]
    methods = oof_result["methods"]
    report_meta = {
        "run_id": metadata.get("run_id"),
        "split_id": metadata.get("split_id"),
        "debug": metadata.get("debug"),
        "scope": f"train_oof_{cfg.benchmark.folds}fold",
        "fold_metadata": metadata.get("fold_metadata"),
        "methods": methods,
        "feature_names": metadata.get("feature_names"),
        "metrics_config": metadata.get("metrics_config"),
        "empty_outputs": oof_result["empty_outputs"],
        "empty_output_share": oof_result["empty_output_share"],
        "note": (
            "OOF только на train; оценка ограничена фиксированными OOF-прогнозами "
            "и неполной разметкой каталога; отсутствие оценки не является "
            "отрицательным ответом"
        ),
    }
    summary = {
        "metadata": report_meta,
        "records": records,
        "fold_records": fold_records,
        "bootstrap": bootstrap,
    }
    _write_json(staging / "oof_summary.json", summary)
    _write_json(
        staging / "bootstrap.json",
        {"metadata": report_meta, "comparisons": bootstrap},
    )
    _write_json(
        staging / "fold_results.json",
        {"metadata": report_meta, "records": fold_records},
    )
    table_rows = [
        {
            "protocol": row["protocol"],
            "method": row["method"],
            "metric": row["metric"],
            "k": row["k"],
            "min_label": row["min_label"],
            "value": row["value"],
            "n_total": row["n_total"],
            "n_scored": row["n_scored"],
            "exclusions_json": json.dumps(row["exclusions"], ensure_ascii=False),
            "diagnostics_json": json.dumps(row["diagnostics"], ensure_ascii=False),
            "fold": row["fold"],
        }
        for row in [*records, *fold_records]
    ]
    pl.DataFrame(table_rows).write_parquet(staging / "oof_table.parquet")
    oof_result["per_request"].write_parquet(staging / "oof_per_request.parquet")
    oof_result["fold_per_request"].write_parquet(
        staging / "fold_per_request.parquet"
    )
    if validation_result is not None:
        vdir = staging / "validation"
        vdir.mkdir(parents=True, exist_ok=True)
        _write_json(
            vdir / "validation_summary.json",
            {
                "metadata": validation_result["metadata"],
                "records": validation_result["records"],
            },
        )
        validation_result["per_request"].write_parquet(
            vdir / "per_request.parquet"
        )


def _compute_validation_from_saved(
    cfg, root: Path
) -> dict:
    vdir = root / "validation"
    judgments_path = vdir / "judgments.parquet"
    jp_path = vdir / "predictions_judged_pool.parquet"
    fc_path = vdir / "predictions_full_catalog.parquet"
    judgments = pl.read_parquet(judgments_path)
    metadata = _read_json(vdir / "metadata.json")
    ids = sorted(pl.read_parquet(vdir / "requests.parquet")[REQUEST_ID].to_list())
    predictions = {}
    methods = metadata.get("methods", [])
    for protocol, path in (
        ("judged_pool", jp_path),
        ("full_catalog", fc_path),
    ):
        frame = pl.read_parquet(path)
        predictions[protocol] = {}
        for method in methods:
            part = frame.filter(pl.col("method") == method).drop("method")
            predictions[protocol][method] = part
    records, frames = evaluate_predictions(
        ids,
        judgments,
        predictions,
        cfg.metrics,
        scope="validation_once",
    )
    per_request = pl.concat(frames, how="vertical")
    return {"records": records, "per_request": per_request, "metadata": metadata}


def _log_mlflow(
    cfg, staging: Path, metadata: dict, oof_result: dict, method_details: dict
) -> dict:
    mlcfg = cfg.benchmark.mlflow
    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri = str(mlcfg.tracking_uri)
    experiment_name = str(mlcfg.experiment_name)
    artifact_location = mlcfg.get("artifact_location", None)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        if artifact_location:
            loc = Path(str(artifact_location)).resolve().as_uri()
            exp_id = client.create_experiment(
                experiment_name, artifact_location=loc
            )
        else:
            exp_id = client.create_experiment(experiment_name)
    else:
        exp_id = experiment.experiment_id
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_id=exp_id)
    oof_records = oof_result["records"]
    metrics_by_method = {}
    for row in oof_records:
        if row["value"] is None:
            continue
        key = re.sub(
            r"[^A-Za-z0-9_.-]",
            "_",
            f"{row['protocol']}_{row['metric']}_{row['k']}",
        )
        metrics_by_method.setdefault(row["method"], {})[f"oof_{key}"] = float(
            row["value"]
        )
    child_runs = {}
    with mlflow.start_run(run_name=f"benchmark_{metadata['run_id']}") as parent:
        mlflow.log_params(
            {
                "run_id": str(metadata["run_id"]),
                "scope": f"train_oof_{cfg.benchmark.folds}fold",
                "n_folds": int(cfg.benchmark.folds),
                "fold_seed": int(metadata["fold_seed"]),
                "split_id": str(metadata.get("split_id")),
                "models": ",".join(oof_result["methods"]),
                "feature_names": ",".join(FEATURE_COLUMNS),
                "empty_output_share": float(oof_result["empty_output_share"]),
            }
        )
        for artifact in (
            "config.yaml",
            "folds.parquet",
            "oof_summary.json",
            "oof_table.parquet",
            "oof_per_request.parquet",
            "bootstrap.json",
            "fold_results.json",
        ):
            path = staging / artifact
            if path.exists():
                mlflow.log_artifact(str(path))
        for method, values in metrics_by_method.items():
            if method == "bm25":
                for key, value in values.items():
                    mlflow.log_metric(f"base_{key}", value)
        for method in method_details:
            safe = safe_model_name(method)
            with mlflow.start_run(run_name=safe, nested=True) as child:
                params = method_details[method]["params"]
                mlflow.log_params(
                    {
                        "method": method,
                        "params_json": json.dumps(
                            params, ensure_ascii=False, sort_keys=True
                        ),
                        "fit_sec_total": method_details[method]["fit_sec_total"],
                        "predict_sec_total": method_details[method][
                            "predict_sec_total"
                        ],
                    }
                )
                for key, value in metrics_by_method.get(method, {}).items():
                    mlflow.log_metric(key, value)
                pred_dir = staging / "predictions" / safe
                if pred_dir.exists():
                    mlflow.log_artifacts(str(pred_dir), artifact_path="predictions")
                model_dir = staging / "models" / safe
                if model_dir.exists():
                    mlflow.log_artifacts(str(model_dir), artifact_path="models")
                child_runs[method] = child.info.run_id
        parent_id = parent.info.run_id
    return {
        "tracking_uri": tracking_uri,
        "experiment_name": experiment_name,
        "experiment_id": exp_id,
        "parent_run_id": parent_id,
        "child_runs": child_runs,
    }


def _prediction_checksums(inputs, details, method_order) -> dict:
    checks = {
        "bm25/judged_pool": _frame_checksum(
            inputs.bm25_judged_predictions, [REQUEST_ID, ITEM_ID, "score"]
        ),
        "bm25/full_catalog": _frame_checksum(
            inputs.bm25_candidate_predictions, [REQUEST_ID, ITEM_ID, "score"]
        ),
    }
    for method in method_order:
        safe = safe_model_name(method)
        checks[f"{safe}/judged_pool"] = _frame_checksum(
            details[method]["judged_pool"], [REQUEST_ID, ITEM_ID, "score"]
        )
        checks[f"{safe}/full_catalog"] = _frame_checksum(
            details[method]["full_catalog"], [REQUEST_ID, ITEM_ID, "score"]
        )
    return checks


def _validate_saved_benchmark(cfg, root: Path) -> dict:
    meta_path = root / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Нет metadata.json: {root}")
    metadata = _read_json(meta_path)
    if metadata.get("format_version") != 2:
        raise ValueError("Unverified legacy benchmark. Run all with a new run_id.")
    snapshot = _benchmark_config_snapshot(cfg)
    if metadata.get("benchmark_config") != snapshot:
        raise ValueError(
            "benchmark config differs from saved run; use a new run_id for all"
        )
    if bool(metadata.get("debug")) != bool(cfg.general.debug):
        raise ValueError("benchmark debug mode differs from config")
    for filename in VALIDATION_INPUTS:
        path = root / "validation" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing validation input: {path}")
        if _sha256_file(path) != metadata.get("validation_checksums", {}).get(filename):
            raise ValueError(f"validation/{filename} checksum mismatch")
    if _read_json(root / "validation" / "metadata.json") != metadata.get("validation"):
        raise ValueError("validation metadata mismatch")
    requests = pl.read_parquet(root / "requests.parquet")
    if _frame_checksum(requests, [REQUEST_ID, "query_text"]) != metadata.get(
        "checksums", {}
    ).get("requests_sha256"):
        raise ValueError("requests.parquet checksum mismatch")
    for key in (
        "folds_sha256",
        "judgments_sha256",
        "candidates_sha256",
        "prediction_checksums",
    ):
        if not metadata.get(key):
            raise ValueError(f"benchmark metadata is missing {key}")
    for filename, columns, key in (
        ("folds.parquet", [REQUEST_ID, "fold"], "folds_sha256"),
        ("judgments.parquet", [REQUEST_ID, ITEM_ID, LABEL], "judgments_sha256"),
        ("candidates.parquet", [REQUEST_ID, ITEM_ID, "source", "source_score", "source_rank"], "candidates_sha256"),
    ):
        path = root / filename
        if not path.exists():
            raise FileNotFoundError(f"Нет файла запуска: {path}")
        frame = pl.read_parquet(path)
        if _frame_checksum(frame, columns) != metadata[key]:
            raise ValueError(f"{filename} checksum mismatch")
    predictions = {}
    methods = metadata.get("benchmark_config", {}).get("models", [])
    for method in ["bm25", *methods]:
        safe = "bm25" if method == "bm25" else safe_model_name(method)
        predictions[method] = {}
        for protocol in ("judged_pool", "full_catalog"):
            path = root / "predictions" / safe / f"{protocol}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"Нет прогнозов {path}")
            frame = pl.read_parquet(path)
            expected = metadata["prediction_checksums"][f"{safe}/{protocol}"]
            if _frame_checksum(frame, [REQUEST_ID, ITEM_ID, "score"]) != expected:
                raise ValueError(f"predictions checksum mismatch: {path}")
            predictions[method][protocol] = frame
    folds = pl.read_parquet(root / "folds.parquet")
    judgments = pl.read_parquet(root / "judgments.parquet")
    candidates = pl.read_parquet(root / "candidates.parquet")
    train_ids = tuple(sorted(folds[REQUEST_ID].to_list()))
    fold_map = dict(folds.select([REQUEST_ID, "fold"]).iter_rows())
    empty_requests = tuple(
        sorted(set(train_ids) - set(candidates[REQUEST_ID].unique().to_list()))
    )
    return {
        "metadata": metadata,
        "folds": folds,
        "judgments": judgments,
        "candidates": candidates,
        "train_ids": train_ids,
        "fold_map": fold_map,
        "empty_requests": empty_requests,
        "predictions": predictions,
        "methods": methods,
    }


def _peak_memory_info() -> dict:
    try:
        if sys.platform in {"linux", "darwin"}:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return {
                "value_bytes": int(peak) * (1024 if sys.platform == "linux" else 1),
                "method": "resource.getrusage(RUSAGE_SELF).ru_maxrss",
            }
        import psutil

        peak = psutil.Process().memory_info().peak_wset
        return {"value_bytes": int(peak), "method": "psutil.Process().memory_info().peak_wset"}
    except Exception as exc:
        return {"value_bytes": None, "method": f"unavailable: {exc}"}


def _evaluate_stage(cfg, root: Path) -> dict:
    saved = _validate_saved_benchmark(cfg, root)
    metadata = saved["metadata"]
    methods = saved["methods"]
    predictions = saved["predictions"]
    inputs = SimpleNamespace(
        train_ids=saved["train_ids"],
        folds=saved["folds"],
        fold_map=saved["fold_map"],
        judgments=saved["judgments"],
        candidates=saved["candidates"],
        empty_requests=saved["empty_requests"],
        bm25_judged_predictions=predictions["bm25"]["judged_pool"],
        bm25_candidate_predictions=predictions["bm25"]["full_catalog"],
    )
    model_predictions = {
        method: {
            "judged_pool": predictions[method]["judged_pool"],
            "full_catalog": predictions[method]["full_catalog"],
        }
        for method in methods
    }
    t0 = time.perf_counter()
    oof_result = evaluate_benchmark_oof(
        inputs, model_predictions, cfg, method_order=methods
    )
    validation_result = _compute_validation_from_saved(cfg, root)
    eval_sec = time.perf_counter() - t0
    staging = _staging_dir(root.parent)
    try:
        updated = dict(metadata)
        timings = dict(updated.get("timings", {}))
        timings["evaluate_sec"] = eval_sec
        updated["timings"] = timings
        updated["selection"] = metadata.get("selection")
        _write_benchmark_reports(
            cfg, staging, updated, oof_result, validation_result
        )
        _write_json(staging / "metadata.json", updated)
        _publish_updates(staging, root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "output_dir": root,
        "metadata": updated,
        "records": oof_result["records"],
        "fold_records": oof_result["fold_records"],
        "bootstrap": oof_result["bootstrap"],
        "validation": validation_result,
        "stage": "evaluate",
    }


def run_benchmark(
    cfg,
    prepared=None,
    *,
    stage: str = "all",
    output_dir: str | Path | None = None,
) -> dict:
    if stage not in BENCHMARK_STAGES:
        raise ValueError(f"benchmark stage must be one of {BENCHMARK_STAGES}")
    from main import _check_prepared_consistency, _validate_benchmark

    _validate_benchmark(cfg)
    debug = bool(cfg.general.debug)
    root = (
        Path(output_dir)
        if output_dir is not None
        else benchmark_output_dir(cfg, debug)
    )
    if stage == "evaluate":
        return _evaluate_stage(cfg, root)

    if prepared is None:
        raise ValueError("stage all requires prepared dataset")
    _require_new_root(root)
    _check_prepared_consistency(cfg, prepared)
    reference = _load_reference(cfg, prepared)
    staging = _staging_dir(root.parent)
    try:
        t_prep = time.perf_counter()
        inputs = prepare_benchmark_inputs(cfg, prepared, with_index=True)
        prep_wall = time.perf_counter() - t_prep
        _save_stage_all_prep(cfg, prepared, inputs, staging)
        _save_bm25_predictions(inputs, staging)
        method_order = [str(m) for m in cfg.benchmark.models]
        pair_stats = pairlogit_pair_stats(
            inputs.judgments,
            max_pairs=int(cfg.benchmark.pairlogit_max_pairs),
        )
        details = _train_oof_models(cfg, inputs, method_order, staging)
        model_predictions = {
            method: {
                "judged_pool": details[method]["judged_pool"],
                "full_catalog": details[method]["full_catalog"],
            }
            for method in method_order
        }
        t0 = time.perf_counter()
        oof_result = evaluate_benchmark_oof(
            inputs, model_predictions, cfg, method_order=method_order
        )
        selection = {
            "full_catalog": _select_best(
                oof_result["records"],
                "full_catalog",
                "recall",
                int(cfg.benchmark.top_k),
                method_order,
            ),
            "judged_pool": _select_best(
                oof_result["records"],
                "judged_pool",
                "ndcg",
                int(cfg.benchmark.top_k),
                method_order,
            ),
            "test_used": False,
        }
        selected_unique = []
        for protocol in ("full_catalog", "judged_pool"):
            method = selection[protocol]["method"]
            if method and method not in selected_unique:
                selected_unique.append(method)
        selection["candidates_differ"] = (
            selection["full_catalog"]["method"] != selection["judged_pool"]["method"]
        )
        final_models = _refit_final_models(cfg, inputs, selected_unique, staging)
        validation_result = _build_validation_predictions(
            cfg, prepared, inputs, selected_unique, staging, reference
        )
        eval_sec = time.perf_counter() - t0

        metadata = {
            "run_id": str(cfg.benchmark.run_id),
            "debug": debug,
            "adapter": prepared.adapter,
            "task": prepared.task,
            "split_id": prepared.split_id,
            "source_mode": prepared.source_mode,
            "raw_fingerprint": prepared.raw_fingerprint,
            "fold_seed": int(cfg.benchmark.get("fold_seed", cfg.general.seed)),
            "fold_metadata": inputs.fold_metadata,
            "feature_names": list(FEATURE_COLUMNS),
            "metrics_config": _benchmark_config_snapshot(cfg)["metrics"],
            "retrieval": _benchmark_config_snapshot(cfg)["retrieval"],
            "benchmark_config": _benchmark_config_snapshot(cfg),
            "pairlogit_stats": pair_stats,
            "methods": ["bm25", *method_order],
            "trained_methods": method_order,
            "model_params": {
                method: details[method]["params"] for method in method_order
            },
            "timings": {
                "prep_wall_sec": prep_wall,
                **inputs.prep_timings,
                "fit_sec_by_method": {
                    method: details[method]["fit_sec_by_fold"]
                    for method in method_order
                },
                "predict_sec_by_method": {
                    method: details[method]["predict_sec_by_fold"]
                    for method in method_order
                },
                "fit_sec_total": {
                    method: details[method]["fit_sec_total"]
                    for method in method_order
                },
                "predict_sec_total": {
                    method: details[method]["predict_sec_total"]
                    for method in method_order
                },
                "evaluate_and_validation_sec": eval_sec,
            },
            "peak_memory": _peak_memory_info(),
            "library_versions": _library_versions(),
            "checksums": {
                "folds_sha256": _frame_checksum(
                    inputs.folds, [REQUEST_ID, "fold"]
                ),
                "judgments_sha256": _frame_checksum(
                    inputs.judgments, [REQUEST_ID, ITEM_ID, LABEL]
                ),
                "candidates_sha256": _frame_checksum(
                    inputs.candidates,
                    [REQUEST_ID, ITEM_ID, "source", "source_score", "source_rank"],
                ),
                "requests_sha256": _frame_checksum(
                    inputs.requests, [REQUEST_ID, "query_text"]
                ),
            },
            "folds_sha256": _frame_checksum(
                inputs.folds, [REQUEST_ID, "fold"]
            ),
            "judgments_sha256": _frame_checksum(
                inputs.judgments, [REQUEST_ID, ITEM_ID, LABEL]
            ),
            "candidates_sha256": _frame_checksum(
                inputs.candidates,
                [REQUEST_ID, ITEM_ID, "source", "source_score", "source_rank"],
            ),
            "prediction_checksums": _prediction_checksums(
                inputs, details, method_order
            ),
            "selection": selection,
            "final_models": final_models,
            "validation": validation_result["metadata"],
            "empty_outputs": oof_result["empty_outputs"],
            "empty_output_share": oof_result["empty_output_share"],
            "test_used": False,
            "format_version": 2,
            "validation_checksums": {
                name: _sha256_file(staging / "validation" / name)
                for name in VALIDATION_INPUTS
            },
        }
        OmegaConf.save(cfg, staging / "config.yaml")
        _write_benchmark_reports(
            cfg, staging, metadata, oof_result, validation_result
        )
        mlflow_info = _log_mlflow(cfg, staging, metadata, oof_result, details)
        metadata["mlflow"] = mlflow_info
        _write_json(staging / "metadata.json", metadata)
        _require_new_root(root)
        staging.rename(root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "output_dir": root,
        "metadata": metadata,
        "records": oof_result["records"],
        "fold_records": oof_result["fold_records"],
        "bootstrap": oof_result["bootstrap"],
        "selection": selection,
        "validation": validation_result,
        "stage": "all",
    }
