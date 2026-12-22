"""Адаптер датасета Wayfair WANDS (закреплённая ревизия)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import polars as pl

from src.data.contracts import (
    ITEM_ID,
    LABEL,
    REQUEST_ID,
    validate_catalog,
    validate_judgments,
    validate_requests,
)
from src.data.dataset import RankingDataset
from src.data.splits import (
    SPLIT,
    SPLIT_NAMES,
    assign_splits,
    splits_checksum,
    validate_split_groups,
)

WANDS_REVISION = "3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5"
WANDS_LABELS = {"Irrelevant": 0, "Partial": 1, "Exact": 2}
CLEANING_RULES_VERSION = "wands-clean-v1"
WANDS_SOURCE_MODES = ("pinned", "local")

# Версионируемая спецификация закреплённого официального набора WANDS.
WANDS_PINNED_SHA256 = {
    "query.csv": "63b61660560fecc33ec490804c7e2b81402ee3e7c31a9cbb5e03736639f68e95",
    "product.csv": "d993926254572e6eba96c8fd87cc549a17fb91ad3748308036eee4cf92b10ac6",
    "label.csv": "c11fe81ad62f17f56f316b0ec9630ebe8fbe1393578cb0ca4f05c17253a180ef",
}

RAW_FILENAMES = {
    "queries": "query.csv",
    "products": "product.csv",
    "labels": "label.csv",
}
RAW_COLUMNS = {
    "queries": ["query_id", "query", "query_class"],
    "products": [
        "product_id",
        "product_name",
        "product_class",
        "category hierarchy",
        "product_description",
        "product_features",
        "rating_count",
        "average_rating",
        "review_count",
    ],
    "labels": ["id", "query_id", "product_id", "label"],
}
NUMERIC_PRODUCT_COLUMNS = ["rating_count", "average_rating", "review_count"]


def _example(df: pl.DataFrame, columns: list[str] | None = None, limit: int = 3):
    cols = columns or list(df.columns)

    def shorten(value):
        if isinstance(value, str) and len(value) > 80:
            return value[:77] + "..."
        return value

    rows = df.select(cols).head(limit).to_dicts()
    return [{key: shorten(value) for key, value in row.items()} for row in rows]


def _require_columns(df: pl.DataFrame, columns: list[str], table: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{table}: отсутствуют обязательные колонки {missing}")


def _require_string(df: pl.DataFrame, col: str, table: str) -> None:
    dtype = df.schema[col]
    if dtype != pl.String:
        raise TypeError(f"{table}.{col} должен быть строкой, получено {dtype}")


def _check_key(df: pl.DataFrame, col: str, table: str, *, unique: bool = False) -> None:
    _require_string(df, col, table)
    bad = df.filter(pl.col(col).is_null() | (pl.col(col).str.strip_chars() == ""))
    if bad.height:
        raise ValueError(
            f"{table}: пустые или null значения в {col}; пример: {_example(bad, [col])}"
        )
    if unique and df[col].n_unique() != df.height:
        dup = df.filter(pl.col(col).is_duplicated())
        raise ValueError(
            f"{table}: дублирующиеся значения в {col}; пример: {_example(dup, [col])}"
        )


def _require_non_empty_text(df: pl.DataFrame, col: str, table: str) -> None:
    _require_string(df, col, table)
    bad = df.filter(pl.col(col).is_null() | (pl.col(col).str.strip_chars() == ""))
    if bad.height:
        raise ValueError(
            f"{table}: пустые значения в {col}; пример: {_example(bad, [col])}"
        )


def read_wands_raw(raw_dir: str | Path) -> dict[str, pl.DataFrame]:
    """Прочитать три TSV-файла WANDS без преобразования ID в числа."""
    raw_dir = Path(raw_dir)
    tables: dict[str, pl.DataFrame] = {}
    for key, filename in RAW_FILENAMES.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Не найден исходный файл WANDS: {path}")
        tables[key] = pl.read_csv(path, separator="\t", infer_schema=False)
    return tables


def _numeric_series(products: pl.DataFrame, col: str) -> pl.Series:
    cleaned = (
        pl.when(pl.col(col).is_null() | (pl.col(col).str.strip_chars() == ""))
        .then(None)
        .otherwise(pl.col(col).str.strip_chars())
    )
    parsed = products.select(cleaned.cast(pl.Float64, strict=False).alias(col))[col]
    bad = products.filter(cleaned.is_not_null() & parsed.is_null())
    if bad.height:
        raise ValueError(
            f"products.{col}: не удалось привести к Float64; "
            f"пример: {_example(bad, ['product_id', col])}"
        )
    return parsed


def _build_requests(queries: pl.DataFrame) -> pl.DataFrame:
    _require_columns(queries, RAW_COLUMNS["queries"], "queries")
    _check_key(queries, "query_id", "queries", unique=True)
    _require_non_empty_text(queries, "query", "queries")
    requests = queries.select(
        [
            pl.col("query_id").alias(REQUEST_ID),
            pl.col("query").alias("query_text"),
            pl.col("query_class"),
        ]
    ).sort(REQUEST_ID)
    validate_requests(requests, require_query_text=True)
    return requests


def _build_catalog(products: pl.DataFrame) -> pl.DataFrame:
    _require_columns(products, RAW_COLUMNS["products"], "products")
    _check_key(products, "product_id", "products", unique=True)
    _require_non_empty_text(products, "product_name", "products")
    catalog = products
    for col in NUMERIC_PRODUCT_COLUMNS:
        catalog = catalog.with_columns(_numeric_series(products, col))
    catalog = catalog.select(
        [
            pl.col("product_id").alias(ITEM_ID),
            pl.col("product_name").alias("title"),
            pl.col("product_class"),
            pl.col("category hierarchy").alias("category_hierarchy"),
            pl.col("product_description"),
            pl.col("product_features"),
            *NUMERIC_PRODUCT_COLUMNS,
        ]
    ).sort(ITEM_ID)
    validate_catalog(catalog, require_title=True)
    return catalog


def _verify_pinned_file(path: Path, source_mode: str, filename: str) -> None:
    if source_mode not in WANDS_SOURCE_MODES:
        raise ValueError(
            f"source_mode must be one of {WANDS_SOURCE_MODES}, got {source_mode!r}"
        )
    if source_mode == "pinned":
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = WANDS_PINNED_SHA256[filename]
        if digest != expected:
            raise ValueError(
                f"{filename} SHA256 {digest} does not match pinned revision "
                f"{WANDS_REVISION} ({expected})"
            )


def load_wands_catalog(
    *,
    processed_dir: str | Path | None = None,
    raw_dir: str | Path | None = None,
    source_mode: str = "pinned",
) -> pl.DataFrame:
    """Загрузить только каталог: из processed Parquet или из product.csv."""
    if source_mode not in WANDS_SOURCE_MODES:
        raise ValueError(
            f"source_mode must be one of {WANDS_SOURCE_MODES}, got {source_mode!r}"
        )
    if processed_dir is not None:
        path = Path(processed_dir) / "catalog.parquet"
        if path.exists():
            catalog = pl.read_parquet(path)
            validate_catalog(catalog, require_title=True)
            return catalog
    if raw_dir is None:
        raise FileNotFoundError(
            "No processed catalog.parquet and raw_dir is not provided"
        )
    path = Path(raw_dir) / "product.csv"
    if not path.exists():
        raise FileNotFoundError(f"Не найден исходный файл WANDS: {path}")
    _verify_pinned_file(path, source_mode, "product.csv")
    products = pl.read_csv(path, separator="\t", infer_schema=False)
    return _build_catalog(products)


def load_wands_requests(
    *,
    processed_dir: str | Path | None = None,
    raw_dir: str | Path | None = None,
    source_mode: str = "pinned",
) -> pl.DataFrame:
    """Загрузить только запросы: из processed Parquet или из query.csv."""
    if source_mode not in WANDS_SOURCE_MODES:
        raise ValueError(
            f"source_mode must be one of {WANDS_SOURCE_MODES}, got {source_mode!r}"
        )
    if processed_dir is not None:
        path = Path(processed_dir) / "requests.parquet"
        if path.exists():
            requests = pl.read_parquet(path)
            validate_requests(requests, require_query_text=True)
            return requests
    if raw_dir is None:
        raise FileNotFoundError(
            "No processed requests.parquet and raw_dir is not provided"
        )
    path = Path(raw_dir) / "query.csv"
    if not path.exists():
        raise FileNotFoundError(f"Не найден исходный файл WANDS: {path}")
    _verify_pinned_file(path, source_mode, "query.csv")
    queries = pl.read_csv(path, separator="\t", infer_schema=False)
    return _build_requests(queries)


def build_wands_dataset(
    raw_dir: str | Path,
    *,
    labels: dict[str, int] | None = None,
    source_mode: str,
) -> RankingDataset:
    """Прочитать, проверить и очистить WANDS, вернуть общий RankingDataset.

    ``source_mode="pinned"`` требует совпадения SHA256 трёх исходников с
    закреплённой ревизией; ``"local"`` — явный режим для фикстур и произвольных
    данных без утверждения о соответствии официальной ревизии.
    """
    if source_mode not in WANDS_SOURCE_MODES:
        raise ValueError(
            f"source_mode must be one of {WANDS_SOURCE_MODES}, got {source_mode!r}"
        )
    hashes = raw_file_sha256(raw_dir)
    if source_mode == "pinned":
        mismatches = {
            name: {"expected": WANDS_PINNED_SHA256[name], "actual": actual}
            for name, actual in hashes.items()
            if actual != WANDS_PINNED_SHA256[name]
        }
        if mismatches:
            raise ValueError(
                "WANDS raw files do not match the pinned revision "
                f"{WANDS_REVISION}: {mismatches}"
            )

    label_map = dict(WANDS_LABELS if labels is None else labels)
    raw = read_wands_raw(raw_dir)
    queries = raw["queries"]
    products = raw["products"]
    raw_labels = raw["labels"]

    for key, frame in (("queries", queries), ("products", products), ("labels", raw_labels)):
        _require_columns(frame, RAW_COLUMNS[key], key)

    # Проверки до удаления строк.
    requests = _build_requests(queries)
    catalog = _build_catalog(products)

    _check_key(raw_labels, "id", "labels")
    _check_key(raw_labels, "query_id", "labels")
    _check_key(raw_labels, "product_id", "labels")

    allowed_text_labels = list(label_map.keys())
    bad_labels = raw_labels.filter(
        pl.col("label").is_null() | ~pl.col("label").is_in(allowed_text_labels)
    )
    if bad_labels.height:
        raise ValueError(
            "labels: недопустимые текстовые метки; "
            f"пример: {_example(bad_labels, ['id', 'query_id', 'product_id', 'label'])}"
        )

    lost_queries = raw_labels.join(
        queries.select("query_id"), on="query_id", how="anti"
    )
    if lost_queries.height:
        raise ValueError(
            "labels: ссылки на неизвестные query_id; "
            f"пример: {_example(lost_queries, ['id', 'query_id', 'product_id', 'label'])}"
        )
    lost_products = raw_labels.join(
        products.select("product_id"), on="product_id", how="anti"
    )
    if lost_products.height:
        raise ValueError(
            "labels: ссылки на неизвестные product_id; "
            f"пример: {_example(lost_products, ['id', 'query_id', 'product_id', 'label'])}"
        )

    # Конфликты: пара с несколькими разными метками исключается целиком.
    pair_stats = raw_labels.group_by(["query_id", "product_id"]).agg(
        pl.len().alias("n_rows"),
        pl.col("label").n_unique().alias("n_labels"),
    )
    conflict_pairs = pair_stats.filter(pl.col("n_labels") > 1).select(
        ["query_id", "product_id"]
    )
    conflicts = (
        raw_labels.join(conflict_pairs, on=["query_id", "product_id"], how="semi")
        .sort(["query_id", "product_id", "id"])
    )

    clean_raw = raw_labels.join(
        conflict_pairs, on=["query_id", "product_id"], how="anti"
    )
    clean_raw = (
        clean_raw.sort(["query_id", "product_id", "id"])
        .unique(subset=["query_id", "product_id"], keep="first", maintain_order=True)
    )

    judgments = (
        clean_raw.select(
            [
                pl.col("query_id").alias(REQUEST_ID),
                pl.col("product_id").alias(ITEM_ID),
                pl.col("label")
                .replace_strict(label_map, return_dtype=pl.Int64)
                .alias(LABEL),
            ]
        )
        .sort([REQUEST_ID, ITEM_ID])
    )

    validate_judgments(judgments, requests, label_map.values(), catalog)

    return RankingDataset(
        requests=requests,
        catalog=catalog,
        candidates=None,
        judgments=judgments,
        labels=label_map,
        conflicts=conflicts,
    )


def judged_pool_pairs(dataset: RankingDataset) -> pl.DataFrame:
    """Ключи размеченных пар для judged_pool (без дублирования таблицы)."""
    return dataset.judgments.select([REQUEST_ID, ITEM_ID])


def save_wands_tables(
    dataset: RankingDataset, processed_dir: str | Path
) -> dict[str, Path]:
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "requests": dataset.requests,
        "catalog": dataset.catalog,
        "judgments": dataset.judgments,
    }
    if dataset.conflicts is not None:
        frames["conflicts"] = dataset.conflicts
    paths: dict[str, Path] = {}
    for name, frame in frames.items():
        path = processed_dir / f"{name}.parquet"
        frame.write_parquet(path)
        paths[name] = path
    return paths


def load_wands_tables(
    processed_dir: str | Path,
    *,
    labels: dict[str, int] | None = None,
) -> RankingDataset:
    processed_dir = Path(processed_dir)
    read = lambda name: pl.read_parquet(processed_dir / f"{name}.parquet")
    conflicts_path = processed_dir / "conflicts.parquet"
    return RankingDataset(
        requests=read("requests"),
        catalog=read("catalog"),
        candidates=None,
        judgments=read("judgments"),
        labels=dict(WANDS_LABELS if labels is None else labels),
        conflicts=pl.read_parquet(conflicts_path) if conflicts_path.exists() else None,
    )


def download_wands_raw(
    raw_dir: str | Path,
    *,
    force: bool = False,
) -> dict[str, str]:
    """Скачать закреплённые файлы WANDS (отдельная явная команда, без сети в тестах)."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for filename in RAW_FILENAMES.values():
        path = raw_dir / filename
        if not path.exists() or force:
            url = (
                "https://raw.githubusercontent.com/wayfair/WANDS/"
                f"{WANDS_REVISION}/dataset/{filename}"
            )
            with urlopen(url) as response:
                path.write_bytes(response.read())
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = WANDS_PINNED_SHA256[filename]
        if hashes[filename] != expected:
            raise ValueError(
                f"Downloaded {filename} SHA256 {hashes[filename]} does not match "
                f"pinned revision {WANDS_REVISION} ({expected})"
            )
    return hashes


def raw_file_sha256(raw_dir: str | Path) -> dict[str, str]:
    raw_dir = Path(raw_dir)
    hashes: dict[str, str] = {}
    for filename in RAW_FILENAMES.values():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Не найден исходный файл WANDS: {path}")
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def request_splits_checksum(splits: pl.DataFrame) -> str:
    return splits_checksum(splits)


def _manifest_core(
    dataset: RankingDataset,
    cfg,
    raw_hashes: dict[str, str],
    source_mode: str,
) -> dict:
    split_cfg = cfg.data.split
    return {
        "manifest_version": 1,
        "source_mode": source_mode,
        "wands_commit": WANDS_REVISION if source_mode == "pinned" else None,
        "raw_sha256": raw_hashes,
        "cleaning_rules_version": CLEANING_RULES_VERSION,
        "labels": {str(k): int(v) for k, v in dataset.labels.items()},
        "seed": int(cfg.general.seed),
        "split_fractions": {
            "train": float(split_cfg.train_fraction),
            "validation": float(split_cfg.validation_fraction),
            "test": float(split_cfg.test_fraction),
        },
        "debug_fraction": float(split_cfg.debug_fraction),
        "normalization": "strip+lower",
        "algorithm": (
            "assign_splits; group_column=query_text; sorted_keys; "
            "numpy.random.default_rng(seed)"
        ),
    }


_MANIFEST_COMPARE_KEYS = (
    "manifest_version",
    "source_mode",
    "wands_commit",
    "raw_sha256",
    "cleaning_rules_version",
    "labels",
    "seed",
    "split_fractions",
    "normalization",
    "algorithm",
)


def build_wands_manifest(
    dataset: RankingDataset,
    splits: pl.DataFrame,
    *,
    cfg,
    raw_hashes: dict[str, str],
    source_mode: str,
) -> dict:
    manifest = _manifest_core(dataset, cfg, raw_hashes, source_mode)
    manifest["numpy_version"] = np.__version__
    manifest["row_counts"] = {
        "requests": dataset.requests.height,
        "catalog": 0 if dataset.catalog is None else dataset.catalog.height,
        "judgments": dataset.judgments.height,
        "conflicts": 0 if dataset.conflicts is None else dataset.conflicts.height,
    }
    manifest["request_splits_rows"] = splits.height
    manifest["request_splits_sha256"] = request_splits_checksum(splits)
    counts = splits.group_by(SPLIT).len().sort(SPLIT)
    manifest["split_counts"] = {
        row[SPLIT]: int(row["len"]) for row in counts.to_dicts()
    }
    return manifest


def _manifest_mismatches(stored: dict, current: dict) -> list[str]:
    mismatches = []
    for key in _MANIFEST_COMPARE_KEYS:
        # Старый manifest без source_mode считаем закреплённым (pinned).
        stored_value = (
            stored.get(key, "pinned") if key == "source_mode" else stored.get(key)
        )
        if stored_value != current.get(key):
            mismatches.append(key)
    return mismatches


def _validate_saved_splits(splits: pl.DataFrame, dataset: RankingDataset) -> None:
    if not {REQUEST_ID, SPLIT}.issubset(splits.columns):
        raise ValueError("request_splits.parquet: нужны колонки request_id и split")
    if splits[REQUEST_ID].null_count() or splits[SPLIT].null_count():
        raise ValueError("request_splits.parquet содержит null")
    if splits[REQUEST_ID].n_unique() != splits.height:
        raise ValueError("request_splits.parquet: request_id должны быть уникальны")
    if set(splits[REQUEST_ID].to_list()) != set(dataset.requests[REQUEST_ID].to_list()):
        raise ValueError("request_splits.parquet не соответствует набору запросов")
    if not set(splits[SPLIT].unique().to_list()).issubset(set(SPLIT_NAMES)):
        raise ValueError("request_splits.parquet содержит неизвестные split")
    validate_split_groups(dataset.requests, splits, group_column="query_text")


def load_or_create_wands_splits(
    dataset: RankingDataset,
    *,
    cfg,
    raw_dir: str | Path,
    processed_dir: str | Path,
    source_mode: str,
) -> pl.DataFrame:
    """Загрузить совместимое разбиение или создать и зафиксировать новое."""
    if source_mode not in WANDS_SOURCE_MODES:
        raise ValueError(
            f"source_mode must be one of {WANDS_SOURCE_MODES}, got {source_mode!r}"
        )
    processed_dir = Path(processed_dir)
    manifest_path = processed_dir / "manifest.json"
    splits_path = processed_dir / "request_splits.parquet"
    raw_hashes = raw_file_sha256(raw_dir)
    current = _manifest_core(dataset, cfg, raw_hashes, source_mode)

    if manifest_path.exists() or splits_path.exists():
        if not (manifest_path.exists() and splits_path.exists()):
            raise ValueError(
                "Неполные артефакты processed_dir: нужны и manifest.json, "
                "и request_splits.parquet"
            )
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = _manifest_mismatches(stored, current)
        if mismatches:
            raise ValueError(
                "Сохранённый manifest несовместим с текущими данными или "
                f"параметрами ({', '.join(mismatches)}). Укажите новый processed_dir "
                "или удалите несовместимые артефакты явно."
            )
        splits = pl.read_parquet(splits_path)
        if request_splits_checksum(splits) != stored.get("request_splits_sha256"):
            raise ValueError(
                "request_splits.parquet не совпадает с контрольной суммой manifest"
            )
        _validate_saved_splits(splits, dataset)
        # Восстановить недостающие таблицы-снимки после проверки raw и manifest.
        table_files = (
            "requests.parquet",
            "catalog.parquet",
            "judgments.parquet",
            "conflicts.parquet",
        )
        missing = [name for name in table_files if not (processed_dir / name).exists()]
        if missing:
            save_wands_tables(dataset, processed_dir)
        return splits

    split_cfg = cfg.data.split
    splits = assign_splits(
        dataset.requests,
        seed=cfg.general.seed,
        train_fraction=split_cfg.train_fraction,
        validation_fraction=split_cfg.validation_fraction,
        test_fraction=split_cfg.test_fraction,
        group_column="query_text",
        debug=False,
        debug_fraction=split_cfg.debug_fraction,
    )
    _validate_saved_splits(splits, dataset)
    manifest = build_wands_manifest(
        dataset, splits, cfg=cfg, raw_hashes=raw_hashes, source_mode=source_mode
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    save_wands_tables(dataset, processed_dir)
    splits.write_parquet(splits_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return splits


def wands_eda_summary(dataset: RankingDataset) -> dict:
    """Короткие статистики EDA по очищенным таблицам WANDS."""
    sizes = dataset.judgments.group_by(REQUEST_ID).len()["len"]
    grades = dataset.judgments.group_by(REQUEST_ID).agg(
        pl.col(LABEL).n_unique().alias("n_grades"),
        pl.col(LABEL).unique().alias("grades"),
    )
    label_counts = {
        name: int(dataset.judgments.filter(pl.col(LABEL) == value).height)
        for name, value in dataset.labels.items()
    }
    missing = {
        "query_class": int(dataset.requests["query_class"].null_count()),
        "product_description": int(dataset.catalog["product_description"].null_count()),
    }
    for col in NUMERIC_PRODUCT_COLUMNS:
        missing[col] = int(dataset.catalog[col].null_count())
    return {
        "requests": dataset.requests.height,
        "catalog": dataset.catalog.height,
        "judgments": dataset.judgments.height,
        "group_size_min": int(sizes.min()),
        "group_size_max": int(sizes.max()),
        "group_size_median": float(sizes.median()),
        "labels": label_counts,
        "missing": missing,
        "queries_with_exact": int(
            dataset.judgments.filter(pl.col(LABEL) == 2)[REQUEST_ID].n_unique()
        ),
        "queries_without_exact": int(
            dataset.requests.height
            - dataset.judgments.filter(pl.col(LABEL) == 2)[REQUEST_ID].n_unique()
        ),
        "queries_multiple_grades": int(grades.filter(pl.col("n_grades") > 1).height),
        "queries_same_grade": int(grades.filter(pl.col("n_grades") == 1).height),
        "queries_only_partial": int(
            grades.filter(pl.col("grades").list.sort() == [1]).height
        ),
        "queries_only_irrelevant": int(
            grades.filter(pl.col("grades").list.sort() == [0]).height
        ),
    }


def _main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Загрузка исходников WANDS")
    parser.add_argument("--raw-dir", default="data/wands/raw")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    hashes = download_wands_raw(args.raw_dir, force=args.force)
    for filename, digest in hashes.items():
        print(f"{filename} {digest}")


if __name__ == "__main__":
    _main()
