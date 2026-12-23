"""Признаки пары «запрос — название товара» без использования разметки."""

from __future__ import annotations

import re

import numpy as np
import polars as pl

FEATURE_SCHEMA_VERSION_V1 = "query_title_overlap_v1"
FEATURE_SCHEMA_VERSION_V2 = "query_title_overlap_bm25_v2"
FEATURE_SCHEMA_VERSION_PERSONAL_V1 = "personal_v1"
FEATURE_SCHEMA_VERSION = FEATURE_SCHEMA_VERSION_V1
TOKENIZATION_SCHEME = "lower_regex_[a-z0-9]+_v1"
_TOKEN_RE = re.compile(r"[a-z0-9]+")
FEATURE_COLUMNS_V1 = [
    "overlap",
    "query_coverage",
    "title_coverage",
    "jaccard",
    "n_query",
    "n_title",
]
FEATURE_COLUMNS_V2 = [*FEATURE_COLUMNS_V1, "bm25_score"]
FEATURE_COLUMNS_PERSONAL_V1 = [
    "hybrid_rank",
    "recent_rank0",
    "views_users_log",
    "als_dot",
    "seen",
    "days_since_last",
    "events_ui",
    "max_action_ui",
    "n_user_items",
    "als_unseen_rank0",
    "is_pop_backfill",
]
FEATURE_COLUMNS = FEATURE_COLUMNS_V1
FEATURE_SCHEMAS = {
    "v1": {
        "version": FEATURE_SCHEMA_VERSION_V1,
        "columns": tuple(FEATURE_COLUMNS_V1),
    },
    "v2": {
        "version": FEATURE_SCHEMA_VERSION_V2,
        "columns": tuple(FEATURE_COLUMNS_V2),
    },
    "personal_v1": {
        "version": FEATURE_SCHEMA_VERSION_PERSONAL_V1,
        "columns": tuple(FEATURE_COLUMNS_PERSONAL_V1),
        "tokenization_scheme": None,
    },
}
SCHEMA_BY_VERSION = {
    spec["version"]: {"name": name, **spec} for name, spec in FEATURE_SCHEMAS.items()
}
KEYS = ["request_id", "item_id"]


def schema_columns(schema_name_or_version: str) -> tuple[str, ...]:
    if schema_name_or_version in FEATURE_SCHEMAS:
        return FEATURE_SCHEMAS[schema_name_or_version]["columns"]
    if schema_name_or_version in SCHEMA_BY_VERSION:
        return SCHEMA_BY_VERSION[schema_name_or_version]["columns"]
    raise ValueError(f"unknown feature schema {schema_name_or_version!r}")


def schema_version(schema_name_or_version: str) -> str:
    if schema_name_or_version in FEATURE_SCHEMAS:
        return FEATURE_SCHEMAS[schema_name_or_version]["version"]
    if schema_name_or_version in SCHEMA_BY_VERSION:
        return schema_name_or_version
    raise ValueError(f"unknown feature schema {schema_name_or_version!r}")


def schema_tokenization_scheme(schema_name_or_version: str) -> str | None:
    name = schema_version(schema_name_or_version)
    spec = SCHEMA_BY_VERSION[name]
    if "tokenization_scheme" in spec:
        return spec["tokenization_scheme"]
    return TOKENIZATION_SCHEME


def add_bm25_score(
    features: pl.DataFrame, bm25_scores: pl.DataFrame
) -> pl.DataFrame:
    """Добавить bm25_score Float32 по точному совпадению ключей пары.

    Нули в отсутствие источника не подставляются: пропущенная или лишняя
    пара, null/NaN/Inf в score вызывают ValueError.
    """
    missing_features = [c for c in KEYS if c not in features.columns]
    if missing_features:
        raise ValueError(f"features: missing required columns {missing_features}")
    missing_scores = [
        c for c in (KEYS + ["score"]) if c not in bm25_scores.columns
    ]
    if missing_scores:
        raise ValueError(f"bm25_scores: missing required columns {missing_scores}")
    if features.select(KEYS).n_unique() != features.height:
        raise ValueError("features must have unique key pairs")
    if bm25_scores.select(KEYS).n_unique() != bm25_scores.height:
        raise ValueError("bm25_scores must have unique key pairs")
    if bm25_scores["score"].null_count() > 0:
        raise ValueError("bm25_scores.score contains nulls")
    dtype = bm25_scores.schema["score"]
    if not dtype.is_numeric() or dtype == pl.Boolean:
        raise TypeError(f"bm25_scores.score must be numeric, got {dtype}")
    values = bm25_scores["score"].cast(pl.Float64).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("bm25_scores.score contains non-finite values")
    f_keys = features.select(KEYS)
    s_keys = bm25_scores.select(KEYS)
    missing_pairs = f_keys.join(s_keys, on=KEYS, how="anti")
    extra_pairs = s_keys.join(f_keys, on=KEYS, how="anti")
    if missing_pairs.height or extra_pairs.height:
        raise ValueError(
            "v2 features require verified bm25_score for every key pair; "
            f"missing={missing_pairs.height}, extra={extra_pairs.height}"
        )
    base_cols = [c for c in features.columns if c not in KEYS]
    score_frame = bm25_scores.select(
        [*KEYS, pl.col("score").cast(pl.Float32).alias("bm25_score")]
    )
    if not score_frame["bm25_score"].is_finite().all():
        raise ValueError("bm25_score is not finite after Float32 conversion")
    result = features.join(score_frame, on=KEYS, how="left")
    if result.height != features.height or result["bm25_score"].null_count() > 0:
        raise ValueError("1:1 bm25_score join failed")
    return result.select([*KEYS, *base_cols, "bm25_score"])


def tokenize_sequence(text: str) -> list[str]:
    """Последовательность токенов (с повторами) для TF и длины документа."""
    return _TOKEN_RE.findall(text.lower())


def tokenize(text: str) -> frozenset[str]:
    """Множество уникальных токенов: lower + регулярное выражение [a-z0-9]+."""
    return frozenset(tokenize_sequence(text))


def _example(df: pl.DataFrame, columns: list[str], limit: int = 3) -> list[dict]:
    return df.select(columns).head(limit).to_dicts()


def _validate_inputs(
    keys: pl.DataFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
) -> None:
    for frame, name, required in (
        (keys, "keys", KEYS),
        (requests, "requests", ["request_id", "query_text"]),
        (catalog, "catalog", ["item_id", "title"]),
    ):
        missing = [col for col in required if col not in frame.columns]
        if missing:
            raise ValueError(f"{name}: missing required columns {missing}")

    keys_missing = [col for col in KEYS if keys.schema[col] != pl.String]
    if keys_missing:
        raise TypeError(f"keys: columns {keys_missing} must be String")
    if keys[KEYS].null_count().to_numpy().sum() > 0:
        raise ValueError("keys contain nulls")
    if keys.select(KEYS).n_unique() != keys.height:
        dup = keys.filter(pl.struct(KEYS).is_duplicated())
        raise ValueError(
            f"keys must have unique (request_id, item_id) pairs; пример: {_example(dup, KEYS)}"
        )

    for col in ("request_id", "query_text"):
        if requests.schema[col] != pl.String:
            raise TypeError(f"requests.{col} must be String, got {requests.schema[col]}")
    if requests["request_id"].null_count() or requests["query_text"].null_count():
        raise ValueError("requests contain nulls in request_id/query_text")
    if requests["request_id"].n_unique() != requests.height:
        raise ValueError("requests.request_id must be unique")

    for col in ("item_id", "title"):
        if catalog.schema[col] != pl.String:
            raise TypeError(f"catalog.{col} must be String, got {catalog.schema[col]}")
    if catalog["item_id"].null_count() or catalog["title"].null_count():
        raise ValueError("catalog contains nulls in item_id/title")
    if catalog["item_id"].n_unique() != catalog.height:
        raise ValueError("catalog.item_id must be unique")

    known_requests = set(requests["request_id"].to_list())
    bad_requests = keys.filter(~pl.col("request_id").is_in(known_requests))
    if bad_requests.height:
        raise ValueError(
            "keys contain unknown request_id; "
            f"пример: {_example(bad_requests, KEYS)}"
        )
    known_items = set(catalog["item_id"].to_list())
    bad_items = keys.filter(~pl.col("item_id").is_in(known_items))
    if bad_items.height:
        raise ValueError(
            f"keys contain unknown item_id; пример: {_example(bad_items, KEYS)}"
        )


def build_features(
    keys: pl.DataFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
) -> pl.DataFrame:
    """Собрать шесть признаков для каждой пары ключей.

    Токенизация выполняется один раз на запрос и один раз на товар.
    Возвращаются ключи и шесть Float32-признаков в фиксированном порядке,
    отсортированные по строковым request_id, item_id.
    """
    _validate_inputs(keys, requests, catalog)

    query_tokens = {
        request_id: tokenize(text)
        for request_id, text in zip(
            requests["request_id"].to_list(), requests["query_text"].to_list()
        )
    }
    title_tokens = {
        item_id: tokenize(title)
        for item_id, title in zip(
            catalog["item_id"].to_list(), catalog["title"].to_list()
        )
    }

    request_ids: list[str] = []
    item_ids: list[str] = []
    rows = {name: [] for name in FEATURE_COLUMNS}
    for request_id, item_id in keys.select(KEYS).iter_rows():
        tokens_a = query_tokens[request_id]
        tokens_b = title_tokens[item_id]
        size_a = len(tokens_a)
        size_b = len(tokens_b)
        overlap = len(tokens_a & tokens_b)
        union = len(tokens_a | tokens_b)
        request_ids.append(request_id)
        item_ids.append(item_id)
        rows["overlap"].append(float(overlap))
        rows["query_coverage"].append(overlap / max(1, size_a))
        rows["title_coverage"].append(overlap / max(1, size_b))
        rows["jaccard"].append(overlap / max(1, union))
        rows["n_query"].append(float(size_a))
        rows["n_title"].append(float(size_b))

    schema = {
        "request_id": pl.String,
        "item_id": pl.String,
        **{name: pl.Float32 for name in FEATURE_COLUMNS},
    }
    output = pl.DataFrame(
        {"request_id": request_ids, "item_id": item_ids, **rows},
        schema=schema,
    ).sort(KEYS)

    if output.height != keys.height:
        raise ValueError("feature output lost key pairs")
    if output.select(KEYS).n_unique() != keys.height:
        raise ValueError("feature output has duplicate key pairs")
    if not output.select(KEYS).sort(KEYS).equals(keys.select(KEYS).sort(KEYS)):
        raise ValueError("feature output changed the set of key pairs")
    return output
