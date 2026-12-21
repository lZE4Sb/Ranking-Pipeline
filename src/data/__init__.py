"""Контракты данных, синтетические фикстуры и разбиения запросов."""

from src.data.contracts import (
    filter_history,
    split_labeled_table,
    validate_candidates,
    validate_catalog,
    validate_dataset,
    validate_events,
    validate_judgments,
    validate_requests,
    validate_vectors,
)
from src.data.splits import assign_splits, attach_split
from src.data.synthetic import (
    DEFAULT_LABELS,
    SyntheticDataset,
    make_history_fixture,
    make_synthetic_dataset,
    make_synthetic_vectors,
)

__all__ = [
    "DEFAULT_LABELS",
    "SyntheticDataset",
    "assign_splits",
    "attach_split",
    "filter_history",
    "make_history_fixture",
    "make_synthetic_dataset",
    "make_synthetic_vectors",
    "split_labeled_table",
    "validate_candidates",
    "validate_catalog",
    "validate_dataset",
    "validate_events",
    "validate_judgments",
    "validate_requests",
    "validate_vectors",
]
