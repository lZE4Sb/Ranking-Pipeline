"""Общий контейнер таблиц датасета для адаптеров."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class RankingDataset:
    requests: pl.DataFrame
    catalog: pl.DataFrame | None
    candidates: pl.DataFrame | None
    judgments: pl.DataFrame
    labels: dict[str, int]
    conflicts: pl.DataFrame | None = None
