"""Обучение и предсказание CatBoostRanker на сгруппированных парах."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID

KEYS = [REQUEST_ID, ITEM_ID]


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


def extract_feature_matrix(
    features: pl.DataFrame, feature_names: list[str] | tuple[str, ...]
) -> np.ndarray:
    names = list(feature_names)
    if not names:
        raise ValueError("feature_names must be a non-empty list")
    missing = [name for name in names if name not in features.columns]
    if missing:
        raise ValueError(f"features: missing required feature columns {missing}")
    matrix = features.select(names).to_numpy().astype(np.float64, copy=False)
    if matrix.ndim != 2 or matrix.shape[1] != len(names):
        raise ValueError("features: unexpected matrix shape")
    return matrix


def attach_labels_exact(
    features: pl.DataFrame, judgments: pl.DataFrame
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
    ).sort(KEYS)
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
) -> TrainingSet:
    """Собрать X, y и группы для обучения; фильтр только по train-настройке."""
    names = tuple(feature_names)
    joined = attach_labels_exact(features, judgments)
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
        joined = joined.sort(KEYS)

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


def fit_catboost_ranker(training_set: TrainingSet, model_cfg) -> CatBoostRanker:
    """Обучить CatBoostRanker по фиксированным параметрам конфига."""
    feature_names = list(training_set.feature_names)
    X = extract_feature_matrix(training_set.features, feature_names)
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
) -> pl.DataFrame:
    """Предсказать scores по одним признакам и вернуть (request_id, item_id, score)."""
    names = list(feature_names)
    _validate_key_frame(features, "features")
    X = extract_feature_matrix(features, names)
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
