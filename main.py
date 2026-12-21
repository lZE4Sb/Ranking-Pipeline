"""Точка входа: загрузка и валидация конфига, установка seed, сводка по синтетике."""

import sys
from pathlib import Path

import polars as pl
from omegaconf import DictConfig, OmegaConf

from src.data import (
    DEFAULT_LABELS,
    assign_splits,
    attach_split,
    make_synthetic_dataset,
    validate_dataset,
)
from src.env import seed_everything

VALID_TASKS = {"search", "provided", "personal", "item"}


def _section(root: DictConfig, name: str) -> DictConfig:
    if name not in root:
        raise ValueError(f"missing required section '{name}'")
    value = root[name]
    if not isinstance(value, DictConfig):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _field(section: DictConfig, path: str):
    if path.split(".")[-1] not in section:
        raise ValueError(f"missing required field '{path}'")
    return section[path.split(".")[-1]]


def _validate_general(root: DictConfig) -> None:
    general = _section(root, "general")

    seed = _field(general, "general.seed")
    if type(seed) is not int:
        raise TypeError(f"general.seed must be an int, got {type(seed).__name__}")
    if not 0 <= seed < 2**32:
        raise ValueError(f"general.seed must be in [0, 2**32), got {seed}")

    debug = _field(general, "general.debug")
    if type(debug) is not bool:
        raise TypeError(f"general.debug must be a bool, got {type(debug).__name__}")


def _is_number(value) -> bool:
    return type(value) in (int, float)


def _validate_data(root: DictConfig) -> None:
    data = _section(root, "data")

    adapter = _field(data, "data.adapter")
    if type(adapter) is not str or not adapter.strip():
        raise TypeError(f"data.adapter must be a non-empty str, got {adapter!r}")

    task = _field(data, "data.task")
    if type(task) is not str or task not in VALID_TASKS:
        raise ValueError(f"data.task must be one of {sorted(VALID_TASKS)}, got {task!r}")

    supported = {("synthetic", "search")}
    if (adapter, task) not in supported:
        raise NotImplementedError(
            f"adapter/task combination {adapter!r}/{task!r} is not implemented; "
            f"supported: {sorted(supported)}"
        )

    labels = _field(data, "data.labels")
    if not isinstance(labels, DictConfig) or len(labels) == 0:
        raise ValueError("data.labels must be a non-empty mapping")
    seen: set[int] = set()
    for name, value in labels.items():
        if type(name) is not str or not name:
            raise ValueError("data.labels keys must be non-empty strings")
        if type(value) is not int:
            raise TypeError(
                f"data.labels.{name} must be an int, got {type(value).__name__}"
            )
        if value in seen:
            raise ValueError(f"data.labels has duplicate value {value}")
        seen.add(value)

    split = _field(data, "data.split")
    if not isinstance(split, DictConfig):
        raise TypeError(f"data.split must be a mapping, got {type(split).__name__}")
    fractions: dict[str, float] = {}
    for name in ("train_fraction", "validation_fraction", "test_fraction", "debug_fraction"):
        value = _field(split, f"data.split.{name}")
        if not _is_number(value):
            raise TypeError(
                f"data.split.{name} must be a number, got {type(value).__name__}"
            )
        if name == "debug_fraction":
            if not 0 < value <= 1:
                raise ValueError(f"data.split.{name} must be in (0, 1], got {value}")
        elif not 0 <= value <= 1:
            raise ValueError(f"data.split.{name} must be in [0, 1], got {value}")
        fractions[name] = float(value)
    total = (
        fractions["train_fraction"]
        + fractions["validation_fraction"]
        + fractions["test_fraction"]
    )
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"data.split fractions must sum to 1, got {total}")


def load_config(path: str | Path = "config.yaml") -> DictConfig:
    """Загрузить и провалидировать YAML-конфиг (используется и в тестах)."""
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"config root must be a mapping, got {type(cfg).__name__}")
    _validate_general(cfg)
    _validate_data(cfg)
    return cfg


def run_synthetic(cfg: DictConfig) -> dict:
    """Собрать, провалидировать и разбить синтетику; вернуть сводку по сплитам."""
    seed = cfg.general.seed
    debug = cfg.general.debug
    data_cfg = cfg.data
    task = data_cfg.task
    split_cfg = data_cfg.split

    if data_cfg.adapter != "synthetic" or task != "search":
        raise NotImplementedError(
            f"adapter/task combination {data_cfg.adapter!r}/{task!r} is not implemented"
        )
    labels = {str(name): data_cfg.labels[name] for name in data_cfg.labels}
    if labels != DEFAULT_LABELS:
        raise ValueError(
            f"synthetic labels must match DEFAULT_LABELS {DEFAULT_LABELS}, got {labels}"
        )

    ds = make_synthetic_dataset(seed=seed)
    is_search = task == "search"
    validate_dataset(
        ds.requests,
        ds.candidates,
        ds.judgments,
        allowed_labels=list(data_cfg.labels.values()),
        catalog=ds.catalog if is_search else None,
        require_query_text=is_search,
        require_catalog=is_search,
    )

    request_splits = assign_splits(
        ds.requests,
        seed=seed,
        train_fraction=split_cfg.train_fraction,
        validation_fraction=split_cfg.validation_fraction,
        test_fraction=split_cfg.test_fraction,
        group_column="query_text" if is_search else None,
        debug=debug,
        debug_fraction=split_cfg.debug_fraction,
    )

    candidates = attach_split(ds.candidates, request_splits)
    judgments = attach_split(ds.judgments, request_splits)

    candidate_pairs = candidates.select(["request_id", "item_id"])
    missed = judgments.filter(pl.col("label") > 0).join(
        candidate_pairs, on=["request_id", "item_id"], how="anti"
    )

    summary = {}
    for name in ("train", "validation", "test"):
        req = request_splits.filter(pl.col("split") == name)
        cand = candidates.filter(pl.col("split") == name)
        judg = judgments.filter(pl.col("split") == name)
        empty = req.join(
            cand.select("request_id").unique(), on="request_id", how="anti"
        )
        missed_split = missed.filter(pl.col("split") == name)
        summary[name] = {
            "requests": req.height,
            "candidates": cand.height,
            "judgments": judg.height,
            "empty_outputs": empty.height,
            "missed_positives": missed_split.height,
        }

    empty_ids = (
        request_splits.select("request_id")
        .join(candidates.select("request_id").unique(), on="request_id", how="anti")[
            "request_id"
        ]
        .to_list()
    )
    positives = judgments.filter(pl.col("label") > 0)
    empty_with_positive = None
    for request_id in sorted(empty_ids):
        pos_items = positives.filter(pl.col("request_id") == request_id)[
            "item_id"
        ].to_list()
        if pos_items:
            split = request_splits.filter(pl.col("request_id") == request_id)["split"][0]
            empty_with_positive = {
                "request_id": request_id,
                "split": split,
                "positive_items": sorted(pos_items),
            }
            break

    return {"summary": summary, "empty_with_positive": empty_with_positive}


def main() -> None:
    """Прочитать конфиг, провалидировать, установить seed и напечатать сводку."""
    cfg = load_config()
    seed = cfg.general.seed
    debug = cfg.general.debug

    seed_everything(seed)

    print(f"Python version: {sys.version}")
    print(f"seed={seed}")
    print(f"debug={debug}")

    result = run_synthetic(cfg)
    print("synthetic split summary:")
    for name, counts in result["summary"].items():
        print(
            f"  {name}: requests={counts['requests']} "
            f"candidates={counts['candidates']} judgments={counts['judgments']} "
            f"empty_outputs={counts['empty_outputs']} "
            f"missed_positives={counts['missed_positives']}"
        )
    example = result["empty_with_positive"]
    if example is not None:
        print(
            "example empty output with positive judgment: "
            f"request_id={example['request_id']} split={example['split']} "
            f"positive_items={example['positive_items']}"
        )


if __name__ == "__main__":
    main()
