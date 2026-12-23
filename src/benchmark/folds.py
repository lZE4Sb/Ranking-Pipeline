"""Групповые фолды по нормализованному тексту запроса (только train)."""

from __future__ import annotations

import hashlib

import numpy as np
import polars as pl

from src.data.contracts import REQUEST_ID

FOLD_ALGORITHM_VERSION = "normalized_query_sorted_shuffle_mod_n_v1"


def build_request_folds(
    requests: pl.DataFrame,
    *,
    n_folds: int,
    seed: int,
) -> tuple[pl.DataFrame, dict]:
    missing = [c for c in (REQUEST_ID, "query_text") if c not in requests.columns]
    if missing:
        raise ValueError(f"requests: missing required columns {missing}")
    if type(n_folds) is not int or n_folds < 2:
        raise ValueError(f"n_folds must be an int >= 2, got {n_folds!r}")
    for col in (REQUEST_ID, "query_text"):
        if requests.schema[col] != pl.String:
            raise TypeError(f"requests.{col} must be String")
    if requests[REQUEST_ID].null_count() or requests["query_text"].null_count():
        raise ValueError("requests contain nulls in request_id/query_text")
    if requests[REQUEST_ID].n_unique() != requests.height:
        raise ValueError("requests.request_id must be unique")

    norm = {
        request_id: text.strip().lower()
        for request_id, text in requests.select([REQUEST_ID, "query_text"]).iter_rows()
    }
    unique = sorted(set(norm.values()))
    if len(unique) < n_folds:
        raise ValueError(
            f"not enough unique normalized query texts ({len(unique)}) for {n_folds} folds"
        )
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    group_fold = {phrase: pos % n_folds for pos, phrase in enumerate(unique)}
    rows = [(rid, group_fold[norm[rid]]) for rid in sorted(norm)]
    folds = pl.DataFrame(
        rows,
        schema={REQUEST_ID: pl.String, "fold": pl.Int64},
        orient="row",
    ).sort(REQUEST_ID)
    checksum = hashlib.sha256(
        "\n".join(f"{rid}\t{fold}" for rid, fold in folds.iter_rows()).encode("utf-8")
    ).hexdigest()
    counts = {
        str(row["fold"]): int(row["len"])
        for row in folds.group_by("fold").len().sort("fold").to_dicts()
    }
    metadata = {
        "algorithm": FOLD_ALGORITHM_VERSION,
        "seed": int(seed),
        "n_folds": int(n_folds),
        "n_requests": folds.height,
        "unique_groups": len(unique),
        "fold_counts": counts,
        "fold_by_request_sha256": checksum,
    }
    return folds, metadata
