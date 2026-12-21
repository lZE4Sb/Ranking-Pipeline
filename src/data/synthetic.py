"""Deterministic synthetic ranking fixtures covering contract edge cases."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl

DEFAULT_LABELS = {"Irrelevant": 0, "Partial": 1, "Exact": 2}


@dataclass(frozen=True)
class SyntheticDataset:
    requests: pl.DataFrame
    catalog: pl.DataFrame
    candidates: pl.DataFrame
    judgments: pl.DataFrame
    labels: dict[str, int]


def make_synthetic_dataset(seed: int = 42) -> SyntheticDataset:
    """Build a small search dataset with all contract edge cases.

    Includes: a group with distinct labels, a request without candidates that
    has a positive judgment, a missed relevant item, a candidate without a
    judgment, a group with only zero labels, a repeated search phrase, and an
    item reused across groups.
    """
    rng = np.random.default_rng(seed)
    labels = dict(DEFAULT_LABELS)

    requests = pl.DataFrame(
        {
            "request_id": ["r1", "r2", "r3", "r4", "r5", "r6"],
            "query_text": [
                "red shoes",
                "red shoes",
                "blue jacket",
                "green hat",
                "black bag",
                "white shirt",
            ],
        }
    )

    item_ids = [f"i{n}" for n in range(1, 11)]
    catalog = pl.DataFrame(
        {
            "item_id": item_ids,
            "title": [f"Product {n}" for n in range(1, 11)],
        }
    )

    candidate_pairs = [
        ("r1", "i1"),
        ("r1", "i2"),
        ("r1", "i3"),
        ("r2", "i4"),
        ("r2", "i5"),
        ("r4", "i6"),
        ("r4", "i7"),
        ("r5", "i1"),
        ("r5", "i8"),
        ("r5", "i9"),
        ("r6", "i9"),
    ]
    candidates = pl.DataFrame(
        {
            "request_id": [pair[0] for pair in candidate_pairs],
            "item_id": [pair[1] for pair in candidate_pairs],
            "score": rng.random(len(candidate_pairs)).round(4).tolist(),
            "price": (rng.random(len(candidate_pairs)) * 100).round(2).tolist(),
        }
    )

    judgment_rows = [
        ("r1", "i1", labels["Irrelevant"]),
        ("r1", "i2", labels["Partial"]),
        ("r1", "i3", labels["Exact"]),
        ("r2", "i4", labels["Exact"]),
        ("r2", "i5", labels["Irrelevant"]),
        # r3 has no candidates, but a positive judgment exists outside them.
        ("r3", "i10", labels["Exact"]),
        # r4: group with only zero labels.
        ("r4", "i6", labels["Irrelevant"]),
        ("r4", "i7", labels["Irrelevant"]),
        # r5: i9 is an unjudged candidate; i1 is reused from r1.
        ("r5", "i1", labels["Partial"]),
        ("r5", "i8", labels["Exact"]),
        # r6: i10 is a missed relevant item (judged outside candidates).
        ("r6", "i9", labels["Irrelevant"]),
        ("r6", "i10", labels["Exact"]),
    ]
    judgments = pl.DataFrame(
        {
            "request_id": [row[0] for row in judgment_rows],
            "item_id": [row[1] for row in judgment_rows],
            "label": [row[2] for row in judgment_rows],
        }
    )

    return SyntheticDataset(
        requests=requests,
        catalog=catalog,
        candidates=candidates,
        judgments=judgments,
        labels=labels,
    )


def make_synthetic_vectors(seed: int = 42, n_items: int = 5, dim: int = 4) -> pl.DataFrame:
    """Small prepared-vectors table with deterministic finite values."""
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n_items, dim)).round(6)
    return pl.DataFrame(
        {
            "item_id": [f"i{n}" for n in range(1, n_items + 1)],
            "vector": values.tolist(),
        }
    )


def make_history_fixture() -> tuple[pl.DataFrame, datetime]:
    """History with events before, exactly at, and after ``as_of``."""
    as_of = datetime(2024, 1, 10, 12, 0, 0)
    events = pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1"],
            "item_id": ["i1", "i2", "i3"],
            "event_type": ["view", "view", "addtocart"],
            "ts": [
                datetime(2024, 1, 10, 11, 0, 0),
                as_of,
                datetime(2024, 1, 10, 13, 0, 0),
            ],
        }
    ).cast({"ts": pl.Datetime("us")})
    return events, as_of
