"""Точка входа: загрузка и валидация конфига, подготовка данных, сводки."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from omegaconf import DictConfig, ListConfig, OmegaConf

from src.baselines import make_baseline
from src.data import (
    DEFAULT_LABELS,
    WANDS_LABELS,
    assign_splits,
    attach_split,
    build_wands_dataset,
    load_or_create_wands_splits,
    make_synthetic_dataset,
    select_debug_groups,
    splits_checksum,
    validate_dataset,
)
from src.env import seed_everything
from src.metrics import METRICS, PROTOCOL_METRICS, evaluate_protocol

VALID_TASKS = {"search", "provided", "personal", "item"}


@dataclass(frozen=True)
class PreparedDataset:
    adapter: str
    task: str
    dataset: object
    request_splits: pl.DataFrame
    candidates: pl.DataFrame | None
    judgments: pl.DataFrame
    debug: bool
    split_seed: int
    split_id: str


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

    supported = {("synthetic", "search"), ("wands", "search")}
    if (adapter, task) not in supported:
        raise NotImplementedError(
            f"adapter/task combination {adapter!r}/{task!r} is not implemented; "
            f"supported: {sorted(supported)}"
        )

    if adapter == "wands":
        for field_name in ("raw_dir", "processed_dir"):
            value = _field(data, f"data.{field_name}")
            if type(value) is not str or not value.strip():
                raise TypeError(
                    f"data.{field_name} must be a non-empty str, got {value!r}"
                )
        source_mode = data.get("source_mode", "pinned")
        if source_mode not in ("pinned", "local"):
            raise ValueError(
                "data.source_mode must be 'pinned' or 'local', "
                f"got {source_mode!r}"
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
    for name in (
        "train_fraction",
        "validation_fraction",
        "test_fraction",
        "debug_fraction",
    ):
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


def _validate_metrics(root: DictConfig) -> None:
    metrics = _section(root, "metrics")

    ks = _field(metrics, "metrics.ks")
    if not isinstance(ks, ListConfig) or len(ks) == 0:
        raise ValueError("metrics.ks must be a non-empty list of positive ints")
    seen_ks: set[int] = set()
    for k in ks:
        if type(k) is not int or k <= 0:
            raise ValueError(f"metrics.ks entries must be positive ints, got {k!r}")
        if k in seen_ks:
            raise ValueError(f"metrics.ks has duplicate value {k}")
        seen_ks.add(k)

    min_label = _field(metrics, "metrics.min_label")
    if type(min_label) is not int:
        raise TypeError(
            f"metrics.min_label must be an int, got {type(min_label).__name__}"
        )

    names = _field(metrics, "metrics.names")
    if not isinstance(names, ListConfig) or len(names) == 0:
        raise ValueError("metrics.names must be a non-empty list")
    seen_names: set[str] = set()
    for name in names:
        if type(name) is not str or name not in METRICS:
            raise ValueError(f"metrics.names contains unknown metric {name!r}")
        if name in seen_names:
            raise ValueError(f"metrics.names has duplicate value {name!r}")
        seen_names.add(name)

    protocols = _field(metrics, "metrics.protocols")
    if not isinstance(protocols, DictConfig):
        raise TypeError(
            f"metrics.protocols must be a mapping, got {type(protocols).__name__}"
        )
    adapter = root["data"]["adapter"]
    for protocol, metric_list in protocols.items():
        if protocol == "full_catalog" and adapter == "wands":
            raise ValueError(
                "protocol 'full_catalog' is not available for wands "
                "without a candidate source"
            )
        if protocol not in PROTOCOL_METRICS:
            raise ValueError(
                f"metrics.protocols contains unknown protocol {protocol!r}"
            )
        if not isinstance(metric_list, ListConfig) or len(metric_list) == 0:
            raise ValueError(
                f"metrics.protocols.{protocol} must be a non-empty list"
            )
        allowed = PROTOCOL_METRICS[protocol]
        for name in metric_list:
            if name not in METRICS:
                raise ValueError(
                    f"metrics.protocols.{protocol} contains unknown metric {name!r}"
                )
            if name not in allowed:
                raise ValueError(
                    f"metric {name!r} is not allowed in protocol {protocol!r}"
                )
            if name not in seen_names:
                raise ValueError(
                    f"metric {name!r} in protocol {protocol!r} "
                    "is missing from metrics.names"
                )


def load_config(path: str | Path = "config.yaml") -> DictConfig:
    """Загрузить и провалидировать YAML-конфиг (используется и в тестах)."""
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"config root must be a mapping, got {type(cfg).__name__}")
    _validate_general(cfg)
    _validate_data(cfg)
    _validate_metrics(cfg)
    return cfg


def prepare_dataset(cfg: DictConfig) -> PreparedDataset:
    """Провалидировать и подготовить данные поддерживаемых адаптеров."""
    seed = cfg.general.seed
    debug = cfg.general.debug
    data_cfg = cfg.data
    adapter = data_cfg.adapter
    task = data_cfg.task

    labels = {str(name): data_cfg.labels[name] for name in data_cfg.labels}
    if adapter == "wands":
        if task != "search":
            raise NotImplementedError(
                f"adapter/task combination {adapter!r}/{task!r} is not implemented"
            )
        if labels != WANDS_LABELS:
            raise ValueError(
                f"wands labels must match WANDS_LABELS {WANDS_LABELS}, got {labels}"
            )
        raw_dir = Path(data_cfg.raw_dir)
        processed_dir = Path(data_cfg.processed_dir)
        source_mode = data_cfg.get("source_mode", "pinned")
        dataset = build_wands_dataset(
            raw_dir, labels=labels, source_mode=source_mode
        )
        splits = load_or_create_wands_splits(
            dataset,
            cfg=cfg,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            source_mode=source_mode,
        )
        if debug:
            splits = select_debug_groups(
                dataset.requests,
                splits,
                seed=seed,
                debug_fraction=data_cfg.split.debug_fraction,
                group_column="query_text",
            )
        judgments = attach_split(dataset.judgments, splits)
        return PreparedDataset(
            adapter=adapter,
            task=task,
            dataset=dataset,
            request_splits=splits,
            candidates=None,
            judgments=judgments,
            debug=bool(debug),
            split_seed=int(seed),
            split_id=splits_checksum(splits),
        )

    if adapter != "synthetic" or task != "search":
        raise NotImplementedError(
            f"adapter/task combination {adapter!r}/{task!r} is not implemented"
        )
    if labels != DEFAULT_LABELS:
        raise ValueError(
            f"synthetic labels must match DEFAULT_LABELS {DEFAULT_LABELS}, got {labels}"
        )

    ds = make_synthetic_dataset(seed=seed)
    validate_dataset(
        ds.requests,
        ds.candidates,
        ds.judgments,
        allowed_labels=list(labels.values()),
        catalog=ds.catalog,
        require_query_text=True,
        require_catalog=True,
    )

    split_cfg = data_cfg.split
    request_splits = assign_splits(
        ds.requests,
        seed=seed,
        train_fraction=split_cfg.train_fraction,
        validation_fraction=split_cfg.validation_fraction,
        test_fraction=split_cfg.test_fraction,
        group_column="query_text",
        debug=debug,
        debug_fraction=split_cfg.debug_fraction,
    )
    candidates = attach_split(ds.candidates, request_splits)
    judgments = attach_split(ds.judgments, request_splits)
    return PreparedDataset(
        adapter=adapter,
        task=task,
        dataset=ds,
        request_splits=request_splits,
        candidates=candidates,
        judgments=judgments,
        debug=bool(debug),
        split_seed=int(seed),
        split_id=splits_checksum(request_splits),
    )


def summarize_dataset(prepared: PreparedDataset) -> dict:
    """Вернуть сводку по сплитам датасета (synthetic — с диагностикой, wands — структурную)."""
    if prepared.adapter == "wands":
        summary = {}
        for name in ("train", "validation", "test"):
            req = prepared.request_splits.filter(pl.col("split") == name)
            judg = prepared.judgments.filter(pl.col("split") == name)
            summary[name] = {
                "requests": req.height,
                "judged_pairs": judg.height,
            }
        return {"adapter": "wands", "summary": summary}

    if prepared.adapter != "synthetic":
        raise NotImplementedError(f"summarize is not implemented for {prepared.adapter!r}")

    request_splits = prepared.request_splits
    candidates = prepared.candidates
    judgments = prepared.judgments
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


def _metric_record(
    split: str, baseline: str, protocol: str, result
) -> dict:
    return {
        "split": split,
        "baseline": baseline,
        "protocol": protocol,
        "metric": result.metric,
        "k": result.k,
        "min_label": result.min_label,
        "value": result.value,
        "n_total": result.n_total,
        "n_scored": result.n_scored,
        "exclusions": result.exclusions,
        "diagnostics": result.diagnostics,
        "per_request": result.per_request,
    }


def run_synthetic(cfg: DictConfig, prepared: PreparedDataset | None = None) -> dict:
    """Обёртка: подготовить synthetic-датасет и вернуть сводку."""
    if prepared is None:
        prepared = prepare_dataset(cfg)
    return summarize_dataset(prepared)


def _check_prepared_consistency(cfg: DictConfig, prepared: PreparedDataset) -> None:
    mismatches = []
    if prepared.adapter != cfg.data.adapter:
        mismatches.append("adapter")
    if prepared.task != cfg.data.task:
        mismatches.append("task")
    if bool(prepared.debug) != bool(cfg.general.debug):
        mismatches.append("debug")
    if int(prepared.split_seed) != int(cfg.general.seed):
        mismatches.append("split_seed")
    if prepared.split_id != splits_checksum(prepared.request_splits):
        mismatches.append("split_id")
    if mismatches:
        raise ValueError(
            "PreparedDataset не соответствует конфигу запуска: "
            + ", ".join(mismatches)
        )


def _save_wands_outputs(
    records: list[dict], output_dir: Path, metadata: dict
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_records = [
        {key: value for key, value in record.items() if key != "per_request"}
        for record in records
    ]
    (output_dir / "validation_baselines_summary.json").write_text(
        json.dumps(
            {"metadata": metadata, "records": summary_records},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    frames = []
    for record in records:
        frame = record["per_request"].with_columns(
            pl.lit(record["split"]).alias("split"),
            pl.lit(record["baseline"]).alias("baseline"),
            pl.lit(record["protocol"]).alias("protocol"),
            pl.lit(record["metric"]).alias("metric"),
            pl.lit(record["k"]).cast(pl.Int64).alias("k"),
            pl.lit(record["min_label"]).cast(pl.Int64).alias("min_label"),
        )
        frames.append(frame)
    schema = {
        "request_id": pl.String,
        "value": pl.Float64,
        "status": pl.String,
        "split": pl.String,
        "baseline": pl.String,
        "protocol": pl.String,
        "metric": pl.String,
        "k": pl.Int64,
        "min_label": pl.Int64,
    }
    per_request = (
        pl.concat(frames, how="vertical") if frames else pl.DataFrame(schema=schema)
    )
    per_request.write_parquet(
        output_dir / "validation_baselines_per_request.parquet"
    )


def run_baselines(
    cfg: DictConfig,
    prepared: PreparedDataset | None = None,
    *,
    output_dir: str | Path | None = None,
) -> list[dict]:
    """Сравнить constant/random baseline на подготовленном датасете."""
    if prepared is None:
        prepared = prepare_dataset(cfg)
    _check_prepared_consistency(cfg, prepared)
    seed = cfg.general.seed
    ks = list(cfg.metrics.ks)
    min_label = cfg.metrics.min_label
    full_names = list(cfg.metrics.protocols.get("full_catalog", []))
    judged_names = list(cfg.metrics.protocols.get("judged_pool", []))

    if prepared.adapter == "wands":
        if full_names:
            raise ValueError("full_catalog requires a candidate source")
        splits_to_eval = ("validation",)
    elif prepared.adapter == "synthetic":
        splits_to_eval = ("train", "validation", "test")
    else:
        raise NotImplementedError(f"baselines are not implemented for {prepared.adapter!r}")

    rows: list[dict] = []
    for split_name in splits_to_eval:
        ids = prepared.request_splits.filter(pl.col("split") == split_name)[
            "request_id"
        ].to_list()
        split_judgments = prepared.judgments.filter(
            pl.col("split") == split_name
        ).select(["request_id", "item_id", "label"])
        pool_keys = split_judgments.select(["request_id", "item_id"])
        if full_names:
            split_candidates = prepared.candidates.filter(
                pl.col("split") == split_name
            ).select(["request_id", "item_id", "score"])
        else:
            split_candidates = None
        for baseline_name in ("constant", "random"):
            full_preds = (
                make_baseline(baseline_name, split_candidates, seed=seed)
                if full_names
                else None
            )
            pool_preds = (
                make_baseline(baseline_name, pool_keys, seed=seed)
                if judged_names
                else None
            )
            for k in ks:
                if full_names:
                    full = evaluate_protocol(
                        "full_catalog",
                        ids,
                        full_preds,
                        split_judgments,
                        k=k,
                        min_label=min_label,
                        metrics=full_names,
                    )
                    for result in full.values():
                        rows.append(
                            _metric_record(
                                split_name, baseline_name, "full_catalog", result
                            )
                        )
                if judged_names:
                    judged = evaluate_protocol(
                        "judged_pool",
                        ids,
                        pool_preds,
                        split_judgments,
                        k=k,
                        min_label=min_label,
                        metrics=judged_names,
                    )
                    for result in judged.values():
                        rows.append(
                            _metric_record(
                                split_name, baseline_name, "judged_pool", result
                            )
                        )

    if prepared.adapter == "wands":
        if output_dir is None:
            output_dir = (
                Path("outputs/wands/debug")
                if prepared.debug
                else Path("outputs/wands")
            )
        split_counts = {
            row["split"]: int(row["len"])
            for row in prepared.request_splits.group_by("split")
            .len()
            .sort("split")
            .to_dicts()
        }
        metadata = {
            "adapter": prepared.adapter,
            "task": prepared.task,
            "debug": bool(prepared.debug),
            "split_seed": int(prepared.split_seed),
            "split_id": prepared.split_id,
            "split_counts": split_counts,
        }
        _save_wands_outputs(rows, Path(output_dir), metadata)
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ranking pipeline entry point")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    """Прочитать конфиг, провалидировать, установить seed и напечатать сводки."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.debug:
        cfg.general.debug = True
    seed = cfg.general.seed
    debug = cfg.general.debug

    seed_everything(seed)

    print(f"Python version: {sys.version}")
    print(f"seed={seed}")
    print(f"debug={debug}")

    prepared = prepare_dataset(cfg)
    result = summarize_dataset(prepared)
    if prepared.adapter == "synthetic":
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
    else:
        print("wands split summary:")
        for name, counts in result["summary"].items():
            print(
                f"  {name}: requests={counts['requests']} "
                f"judged_pairs={counts['judged_pairs']}"
            )

    print("baseline summary:")
    for row in run_baselines(cfg, prepared):
        value = "null" if row["value"] is None else f"{row['value']:.4f}"
        print(
            f"  {row['split']} | {row['baseline']} | {row['protocol']} | "
            f"{row['metric']}@{row['k']} | min_label={row['min_label']} | "
            f"value={value} | n_scored={row['n_scored']}/{row['n_total']} | "
            f"exclusions={row['exclusions']}"
        )


if __name__ == "__main__":
    main()
