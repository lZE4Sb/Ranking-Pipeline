"""Обучение и предсказание CatBoostRanker на сгруппированных парах."""

from __future__ import annotations

import hashlib
import json
import platform
import warnings
from dataclasses import dataclass
from pathlib import Path

import catboost as cb
import numpy as np
import omegaconf
import polars as pl
from catboost import CatBoostRanker, Pool
from omegaconf import OmegaConf

from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.features import (
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_V1,
    FEATURE_COLUMNS_V2,
    FEATURE_SCHEMA_VERSION,
    FEATURE_SCHEMA_VERSION_V1,
    SCHEMA_BY_VERSION,
    TOKENIZATION_SCHEME,
    build_features,
    schema_columns,
    schema_tokenization_scheme,
)

KEYS = [REQUEST_ID, ITEM_ID]
FORBIDDEN_FEATURE_NAMES = {
    REQUEST_ID,
    ITEM_ID,
    "split",
    LABEL,
    "relevance",
    "annotation_id",
}


@dataclass(frozen=True)
class LoadedRanker:
    model: CatBoostRanker
    feature_names: tuple[str, ...]
    tokenization_scheme: str
    feature_schema_version: str
    metadata: dict
    config: dict


@dataclass(frozen=True)
class TrainingSet:
    features: pl.DataFrame
    labels: np.ndarray
    group_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    rows_before: int
    rows_after: int
    groups_before: int
    groups_after: int


def _validate_key_frame(frame: pl.DataFrame, name: str) -> None:
    missing = [col for col in KEYS if col not in frame.columns]
    if missing:
        raise ValueError(f"{name}: missing required columns {missing}")
    for col in KEYS:
        if frame.schema[col] != pl.String:
            raise TypeError(f"{name}.{col} must be String, got {frame.schema[col]}")
    if frame[KEYS].null_count().to_numpy().sum() > 0:
        raise ValueError(f"{name} contains null keys")
    if frame.select(KEYS).n_unique() != frame.height:
        raise ValueError(f"{name} must have unique (request_id, item_id) pairs")


def validate_feature_names(
    feature_names: list[str] | tuple[str, ...],
    *,
    feature_schema_version: str | None = None,
) -> tuple[str, ...]:
    if not isinstance(feature_names, (list, tuple)) or len(feature_names) == 0:
        raise ValueError("feature_names must be a non-empty list")
    names = list(feature_names)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("feature_names must contain non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError("feature_names must be unique")
    forbidden = [name for name in names if name in FORBIDDEN_FEATURE_NAMES]
    if forbidden:
        raise ValueError(f"feature_names contain forbidden columns: {forbidden}")
    if feature_schema_version is None:
        allowed = tuple(dict.fromkeys([*FEATURE_COLUMNS_V1, *FEATURE_COLUMNS_V2]))
    else:
        allowed = schema_columns(feature_schema_version)
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise ValueError(
            f"feature_names contain columns outside allowed schema: {unknown}"
        )
    return tuple(names)


def extract_feature_matrix(
    features: pl.DataFrame,
    feature_names: list[str] | tuple[str, ...],
    *,
    feature_schema_version: str | None = None,
) -> np.ndarray:
    names = list(
        validate_feature_names(
            feature_names, feature_schema_version=feature_schema_version
        )
    )
    missing = [name for name in names if name not in features.columns]
    if missing:
        raise ValueError(f"features: missing required feature columns {missing}")
    for name in names:
        dtype = features.schema[name]
        if not dtype.is_numeric() or dtype == pl.Boolean:
            raise TypeError(f"features.{name} must be numeric, got {dtype}")
        if features[name].null_count() > 0:
            raise ValueError(f"features.{name} contains nulls")
    matrix = features.select(names).to_numpy().astype(np.float64, copy=False)
    if matrix.ndim != 2 or matrix.shape[1] != len(names):
        raise ValueError("features: unexpected matrix shape")
    if not np.isfinite(matrix).all():
        raise ValueError("features contain NaN or infinite values")
    return matrix


def attach_labels_exact(
    features: pl.DataFrame,
    judgments: pl.DataFrame,
    *,
    preserve_row_order: bool = False,
) -> pl.DataFrame:
    """Присоединить label по обоим ключам с проверкой 1:1 и числа строк."""
    _validate_key_frame(features, "features")
    _validate_key_frame(judgments, "judgments")
    if LABEL in features.columns:
        raise ValueError("features must not contain a label column")
    if LABEL not in judgments.columns:
        raise ValueError("judgments: missing required column 'label'")
    if judgments[LABEL].null_count() > 0:
        raise ValueError("judgments.label contains nulls")
    if not judgments.schema[LABEL].is_integer():
        raise TypeError(
            f"judgments.label must have an integer dtype, got {judgments.schema[LABEL]}"
        )
    if features.height != judgments.height:
        raise ValueError(
            "features/judgments row count mismatch: "
            f"{features.height} != {judgments.height}"
        )

    missing_in_features = judgments.select(KEYS).join(
        features.select(KEYS), on=KEYS, how="anti"
    )
    if missing_in_features.height:
        raise ValueError(
            "features are missing pairs present in judgments: "
            f"{missing_in_features.head(3).to_dicts()}"
        )
    extra_in_features = features.select(KEYS).join(
        judgments.select(KEYS), on=KEYS, how="anti"
    )
    if extra_in_features.height:
        raise ValueError(
            "features contain pairs absent in judgments: "
            f"{extra_in_features.head(3).to_dicts()}"
        )

    joined = features.join(
        judgments.select([*KEYS, LABEL]), on=KEYS, how="left"
    )
    if not preserve_row_order:
        joined = joined.sort(KEYS)
    if joined.height != features.height or joined[LABEL].null_count() > 0:
        raise ValueError("1:1 label join failed")
    return joined


def validate_contiguous_groups(group_ids) -> None:
    seen: set[str] = set()
    previous = None
    for group_id in group_ids:
        if group_id != previous:
            if group_id in seen:
                raise ValueError("group ids must be contiguous after sorting")
            seen.add(group_id)
            previous = group_id


def prepare_training_set(
    features: pl.DataFrame,
    judgments: pl.DataFrame,
    *,
    feature_names: list[str] | tuple[str, ...],
    drop_constant_groups: bool,
    feature_schema_version: str | None = None,
    preserve_row_order: bool = False,
) -> TrainingSet:
    """Собрать X, y и группы для обучения; фильтр только по train-настройке."""
    names = validate_feature_names(
        feature_names, feature_schema_version=feature_schema_version
    )
    # Проверить признаки до присоединения y: null/NaN/Inf и тип колонок.
    extract_feature_matrix(
        features, names, feature_schema_version=feature_schema_version
    )
    joined = attach_labels_exact(
        features, judgments, preserve_row_order=preserve_row_order
    )
    rows_before = joined.height
    groups_before = joined[REQUEST_ID].n_unique()

    if drop_constant_groups:
        stats = joined.group_by(REQUEST_ID).agg(
            pl.col(LABEL).n_unique().alias("n_grades")
        )
        constant_ids = sorted(
            stats.filter(pl.col("n_grades") == 1)[REQUEST_ID].to_list()
        )
        if constant_ids:
            joined = joined.filter(~pl.col(REQUEST_ID).is_in(constant_ids))
    if not preserve_row_order:
        joined = joined.sort(KEYS)

    if joined.height == 0:
        raise ValueError("train is empty after filtering constant groups")

    missing_features = [name for name in names if name not in joined.columns]
    if missing_features:
        raise ValueError(
            f"features: missing required feature columns {missing_features}"
        )
    group_ids = tuple(joined[REQUEST_ID].to_list())
    validate_contiguous_groups(group_ids)
    labels = joined[LABEL].to_numpy().astype(np.int64, copy=False)
    if labels.shape != (joined.height,):
        raise ValueError("labels shape mismatch")
    return TrainingSet(
        features=joined.select([*KEYS, *names]),
        labels=labels,
        group_ids=group_ids,
        feature_names=names,
        rows_before=rows_before,
        rows_after=joined.height,
        groups_before=groups_before,
        groups_after=joined[REQUEST_ID].n_unique(),
    )


def fit_catboost_ranker(
    training_set: TrainingSet,
    model_cfg,
    *,
    feature_schema_version: str | None = None,
) -> CatBoostRanker:
    """Обучить CatBoostRanker по фиксированным параметрам конфига."""
    feature_names = list(training_set.feature_names)
    X = extract_feature_matrix(
        training_set.features, feature_names,
        feature_schema_version=feature_schema_version,
    )
    pool = Pool(
        data=X,
        label=training_set.labels,
        group_id=list(training_set.group_ids),
        feature_names=feature_names,
    )
    model = CatBoostRanker(
        loss_function=str(model_cfg.loss_function),
        iterations=int(model_cfg.iterations),
        depth=int(model_cfg.depth),
        learning_rate=float(model_cfg.learning_rate),
        random_seed=int(model_cfg.random_seed),
        task_type=str(model_cfg.task_type),
        thread_count=int(model_cfg.thread_count),
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(pool)
    return model


def predict_ranker(
    model,
    features: pl.DataFrame,
    feature_names: list[str] | tuple[str, ...],
    *,
    feature_schema_version: str | None = None,
) -> pl.DataFrame:
    """Предсказать scores по одним признакам и вернуть (request_id, item_id, score)."""
    names = list(feature_names)
    _validate_key_frame(features, "features")
    X = extract_feature_matrix(
        features, names, feature_schema_version=feature_schema_version
    )
    if features.height == 0:
        return pl.DataFrame(
            schema={REQUEST_ID: pl.String, ITEM_ID: pl.String, "score": pl.Float64}
        )
    scores = np.asarray(model.predict(X), dtype=np.float64)
    if scores.shape != (features.height,):
        raise ValueError(
            f"unexpected prediction shape {scores.shape}, expected {(features.height,)}"
        )
    if not np.isfinite(scores).all():
        raise ValueError("ranker produced non-finite scores")

    output = pl.DataFrame(
        {
            REQUEST_ID: features[REQUEST_ID].to_list(),
            ITEM_ID: features[ITEM_ID].to_list(),
            "score": scores,
        },
        schema={
            REQUEST_ID: pl.String,
            ITEM_ID: pl.String,
            "score": pl.Float64,
        },
    ).sort(KEYS)
    if output.height != features.height:
        raise ValueError("prediction row count mismatch")
    if output.select(KEYS).n_unique() != features.height:
        raise ValueError("predictions have duplicate key pairs")
    if not output.select(KEYS).sort(KEYS).equals(
        features.select(KEYS).sort(KEYS)
    ):
        raise ValueError("predictions changed the set of key pairs")
    return output


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_ranker_run(experiment: dict, cfg, output_dir: str | Path) -> dict[str, Path]:
    """Сохранить модель, схему признаков, конфиг, метаданные и отчёты запуска."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = experiment["model"]
    paths: dict[str, Path] = {}

    schema_version = str(
        experiment.get("feature_schema_version", FEATURE_SCHEMA_VERSION_V1)
    )
    expected_columns = tuple(schema_columns(schema_version))
    tokenization_scheme = schema_tokenization_scheme(schema_version)
    feature_names = tuple(experiment["feature_names"])
    if feature_names != expected_columns:
        raise ValueError(
            "feature_names do not match registered schema "
            f"{schema_version}: expected {expected_columns}, got {feature_names}"
        )
    if tuple(model.feature_names_) != feature_names:
        raise ValueError("model feature names mismatch before saving")
    model_path = output_dir / "model.cbm"
    model.save_model(str(model_path))
    paths["model"] = model_path

    feature_schema = {
        "feature_names": list(feature_names),
        "tokenization_scheme": tokenization_scheme,
        "feature_schema_version": schema_version,
    }
    feature_schema_path = output_dir / "feature_schema.json"
    feature_schema_path.write_text(
        json.dumps(feature_schema, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    paths["feature_schema"] = feature_schema_path

    config_path = output_dir / "config.yaml"
    OmegaConf.save(cfg, config_path)
    paths["config"] = config_path

    metadata = dict(experiment["metadata"])
    metadata["feature_names"] = list(feature_names)
    metadata["tokenization_scheme"] = tokenization_scheme
    metadata["feature_schema_version"] = schema_version
    metadata["training_stats"] = experiment["training_stats"]
    metadata["library_versions"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "polars": pl.__version__,
        "catboost": cb.__version__,
        "omegaconf": omegaconf.__version__,
    }
    metadata["artifact_sha256"] = {
        "model.cbm": _sha256_file(model_path),
        "feature_schema.json": _sha256_file(feature_schema_path),
        "config.yaml": _sha256_file(config_path),
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    paths["metadata"] = metadata_path

    predictions_path = output_dir / "predictions.parquet"
    experiment["predictions"].write_parquet(predictions_path)
    paths["predictions"] = predictions_path

    summary_payload = {
        "metadata": metadata,
        "training_stats": experiment["training_stats"],
        "summary": experiment["summary_records"],
        "comparison": experiment["comparison"],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    paths["summary"] = summary_path

    per_request_path = output_dir / "per_request.parquet"
    experiment["per_request"].write_parquet(per_request_path)
    paths["per_request"] = per_request_path
    return paths


def load_ranker_run(artifact_dir: str | Path) -> LoadedRanker:
    """Загрузить сохранённый запуск ранкера с проверкой комплектности."""
    artifact_dir = Path(artifact_dir)
    required = ["model.cbm", "feature_schema.json", "metadata.json", "config.yaml"]
    missing = [name for name in required if not (artifact_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Неполный комплект артефакта ранкера в {artifact_dir}: {missing}"
        )
    schema = json.loads(
        (artifact_dir / "feature_schema.json").read_text(encoding="utf-8")
    )
    metadata = json.loads(
        (artifact_dir / "metadata.json").read_text(encoding="utf-8")
    )

    checksums = metadata.get("artifact_sha256")
    checked_files = ("model.cbm", "feature_schema.json", "config.yaml")
    if checksums is None:
        warnings.warn(
            "artifact metadata has no artifact_sha256; model content checksum "
            "is not verified (legacy artifact)",
            RuntimeWarning,
        )
    else:
        if not isinstance(checksums, dict) or any(
            name not in checksums for name in checked_files
        ):
            raise ValueError(
                "artifact_sha256 must contain checksums for "
                "model.cbm, feature_schema.json, config.yaml"
            )
        for name in checked_files:
            actual = _sha256_file(artifact_dir / name)
            if actual != checksums[name]:
                raise ValueError(
                    f"artifact checksum mismatch for {name}: "
                    f"expected {checksums[name]}, actual {actual}"
                )

    feature_names = tuple(schema.get("feature_names", []))
    if not feature_names or any(
        not isinstance(name, str) or not name for name in feature_names
    ):
        raise ValueError("feature_schema.json: некорректный список признаков")

    schema_version = schema.get("feature_schema_version")
    metadata_version = metadata.get("feature_schema_version")
    if schema_version != metadata_version or schema_version not in SCHEMA_BY_VERSION:
        raise ValueError(
            "feature schema version mismatch: "
            f"schema={schema_version!r}, metadata={metadata_version!r}, "
            f"registered={sorted(SCHEMA_BY_VERSION)}"
        )
    expected_token = schema_tokenization_scheme(schema_version)
    schema_token = schema.get("tokenization_scheme")
    metadata_token = metadata.get("tokenization_scheme")
    if schema_token != metadata_token or schema_token != expected_token:
        raise ValueError(
            "tokenization scheme mismatch: "
            f"schema={schema_token!r}, metadata={metadata_token!r}, "
            f"expected={expected_token!r}"
        )
    expected_names = tuple(schema_columns(schema_version))
    if feature_names != expected_names:
        raise ValueError(
            "ranker feature names mismatch: names do not match registered schema "
            f"{schema_version}: expected={expected_names}, schema={feature_names}"
        )

    model = CatBoostRanker()
    model.load_model(str(artifact_dir / "model.cbm"))
    model_names = tuple(getattr(model, "feature_names_", ()) or ())
    metadata_names_raw = metadata.get("feature_names")
    metadata_names = (
        tuple(metadata_names_raw) if isinstance(metadata_names_raw, list) else ()
    )
    if metadata_names != feature_names or model_names != feature_names:
        raise ValueError(
            "ranker feature names mismatch: "
            f"schema={feature_names}, metadata={metadata_names}, model={model_names}"
        )

    config = OmegaConf.to_container(
        OmegaConf.load(artifact_dir / "config.yaml"), resolve=True
    )
    return LoadedRanker(
        model=model,
        feature_names=feature_names,
        tokenization_scheme=None if schema_token is None else str(schema_token),
        feature_schema_version=str(schema_version),
        metadata=metadata,
        config=config,
    )


def predict_loaded_ranker(
    loaded: LoadedRanker, features: pl.DataFrame
) -> pl.DataFrame:
    if loaded.feature_schema_version not in SCHEMA_BY_VERSION:
        raise ValueError(
            "unknown feature schema version in artifact: "
            f"{loaded.feature_schema_version!r}"
        )
    expected_token = schema_tokenization_scheme(loaded.feature_schema_version)
    if loaded.tokenization_scheme != expected_token:
        raise ValueError(
            "tokenization scheme mismatch: "
            f"artifact={loaded.tokenization_scheme!r}, expected={expected_token!r}"
        )
    return predict_ranker(
        loaded.model,
        features,
        loaded.feature_names,
        feature_schema_version=loaded.feature_schema_version,
    )


def predict_from_artifact(
    artifact_dir: str | Path,
    keys: pl.DataFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
) -> pl.DataFrame:
    loaded = load_ranker_run(artifact_dir)
    features = build_features(keys, requests, catalog)
    return predict_loaded_ranker(loaded, features)
