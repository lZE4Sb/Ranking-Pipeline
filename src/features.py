"""Признаки пары «запрос — название товара» без использования разметки."""

from __future__ import annotations

import re

import polars as pl

FEATURE_SCHEMA_VERSION = "query_title_overlap_v1"
TOKENIZATION_SCHEME = "lower_regex_[a-z0-9]+_v1"
_TOKEN_RE = re.compile(r"[a-z0-9]+")
FEATURE_COLUMNS = [
    "overlap",
    "query_coverage",
    "title_coverage",
    "jaccard",
    "n_query",
    "n_title",
]
KEYS = ["request_id", "item_id"]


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
