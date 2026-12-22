"""Проверки зафиксированных сплитов WANDS, manifest и debug-режима."""

import json
from pathlib import Path

import polars as pl
import pytest
from omegaconf import OmegaConf

from main import load_config, prepare_dataset, run_baselines, summarize_dataset
from src.data.wands import wands_eda_summary

QUERY_HEADER = "query_id\tquery\tquery_class"
PRODUCT_HEADER = (
    "product_id\tproduct_name\tproduct_class\tcategory hierarchy\t"
    "product_description\tproduct_features\trating_count\taverage_rating\treview_count"
)
LABEL_HEADER = "id\tquery_id\tproduct_id\tlabel"


def _write_split_fixture(root: Path, n_queries: int = 6):
    raw = root / "raw"
    raw.mkdir(parents=True)
    queries = [f"q{i}\tquery {i}\tClass{i}" for i in range(n_queries)]
    products = [
        f"p{i}\tProduct {i}\tClass\tCat / Sub\tdesc\tfeat\t1.0\t4.0\t1.0"
        for i in range(n_queries)
    ]
    labels = []
    for i in range(n_queries):
        labels.append(f"a{i}\tq{i}\tp{i}\tExact")
        labels.append(f"b{i}\tq{i}\tp{i}\tPartial")
    # разные метки в одной паре -> конфликт, исключим и сделаем чистую пару
    labels = [f"a{i}\tq{i}\tp{i}\tExact" for i in range(n_queries)]
    (raw / "query.csv").write_text("\n".join([QUERY_HEADER, *queries]) + "\n", encoding="utf-8")
    (raw / "product.csv").write_text(
        "\n".join([PRODUCT_HEADER, *products]) + "\n", encoding="utf-8"
    )
    (raw / "label.csv").write_text("\n".join([LABEL_HEADER, *labels]) + "\n", encoding="utf-8")
    return raw


def _wands_cfg(
    tmp_path: Path,
    raw_dir: Path,
    processed_dir: Path,
    *,
    source_mode: str = "local",
):
    cfg = load_config("configs/wands.yaml")
    cfg.data.raw_dir = str(raw_dir)
    cfg.data.processed_dir = str(processed_dir)
    cfg.data.source_mode = source_mode
    return cfg


def test_wands_config_valid_and_forbids_full_catalog(tmp_path):
    cfg = load_config("configs/wands.yaml")
    assert cfg.data.adapter == "wands"
    assert list(cfg.metrics.protocols.keys()) == ["judged_pool"]

    bad = OmegaConf.load("configs/wands.yaml")
    bad.metrics.protocols.full_catalog = ["ndcg"]
    path = tmp_path / "bad_wands.yaml"
    OmegaConf.save(bad, path)
    with pytest.raises(ValueError, match="full_catalog"):
        load_config(path)


def test_frozen_splits_manifest_and_debug_do_not_overwrite(tmp_path):
    raw = _write_split_fixture(tmp_path)
    processed = tmp_path / "processed"
    cfg = _wands_cfg(tmp_path, raw, processed)

    prepared = prepare_dataset(cfg)
    summary = summarize_dataset(prepared)["summary"]
    assert sum(part["requests"] for part in summary.values()) == 6

    splits_path = processed / "request_splits.parquet"
    manifest_path = processed / "manifest.json"
    splits_bytes = splits_path.read_bytes()
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    for key in (
        "source_mode",
        "raw_sha256",
        "cleaning_rules_version",
        "seed",
        "split_fractions",
        "normalization",
        "numpy_version",
        "row_counts",
        "request_splits_sha256",
    ):
        assert key in manifest
    assert manifest["source_mode"] == "local"
    assert manifest["wands_commit"] is None

    # метаданные подготовки неизменяемы и заполнены
    assert prepared.debug is False
    assert prepared.split_seed == 42
    assert prepared.split_id
    assert str(tmp_path) not in manifest_bytes.decode("utf-8")
    assert "C:\\" not in manifest_bytes.decode("utf-8")

    full_splits = pl.read_parquet(splits_path)
    assert full_splits.height == 6
    assert set(full_splits["split"].unique().to_list()) <= {"train", "validation", "test"}

    # debug не перезаписывает полные артефакты и сохраняет назначение сплитов
    cfg.general.debug = True
    debug_prepared = prepare_dataset(cfg)
    assert splits_path.read_bytes() == splits_bytes
    assert manifest_path.read_bytes() == manifest_bytes
    debug_splits = debug_prepared.request_splits
    assert 0 < debug_splits.height < full_splits.height
    joined = debug_splits.join(full_splits, on="request_id", suffix="_full")
    assert (joined["split"] == joined["split_full"]).all()
    # каталог остаётся полным
    assert debug_prepared.dataset.catalog.height == 6

    # повторный полный запуск использует сохранённое разбиение
    cfg.general.debug = False
    again = prepare_dataset(cfg)
    assert again.request_splits.sort("request_id").equals(full_splits.sort("request_id"))


def test_missing_snapshot_table_is_restored(tmp_path):
    raw = _write_split_fixture(tmp_path)
    processed = tmp_path / "processed"
    cfg = _wands_cfg(tmp_path, raw, processed)
    prepare_dataset(cfg)
    catalog_before = (processed / "catalog.parquet").read_bytes()
    splits_before = (processed / "request_splits.parquet").read_bytes()

    (processed / "catalog.parquet").unlink()
    prepare_dataset(cfg)
    assert (processed / "catalog.parquet").exists()
    assert (processed / "catalog.parquet").read_bytes() == catalog_before
    assert (processed / "request_splits.parquet").read_bytes() == splits_before


def test_pinned_mode_rejects_tmp_fixture_before_writing(tmp_path):
    raw = _write_split_fixture(tmp_path)
    processed = tmp_path / "processed"
    cfg = _wands_cfg(tmp_path, raw, processed, source_mode="pinned")
    with pytest.raises(ValueError, match="pinned"):
        prepare_dataset(cfg)
    assert not processed.exists()


def test_mixing_prepared_full_and_debug_cfg_rejected(tmp_path):
    raw = _write_split_fixture(tmp_path)
    cfg = _wands_cfg(tmp_path, raw, tmp_path / "processed")
    prepared = prepare_dataset(cfg)
    cfg.general.debug = True
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="PreparedDataset"):
        run_baselines(cfg, prepared, output_dir=out)
    assert not out.exists()

    cfg.general.debug = False
    cfg.general.seed = 7
    with pytest.raises(ValueError, match="split_seed"):
        run_baselines(cfg, prepared, output_dir=out)

    cfg.general.seed = 42
    cfg.data.source_mode = "pinned"
    with pytest.raises(ValueError, match="source_mode"):
        run_baselines(cfg, prepared, output_dir=out)
    cfg.data.source_mode = "local"

    cfg.data.split.debug_fraction = 0.2
    with pytest.raises(ValueError, match="debug_fraction"):
        run_baselines(cfg, prepared, output_dir=out)
    cfg.data.split.debug_fraction = 0.1

    cfg.data.split.validation_fraction = 0.1
    cfg.data.split.test_fraction = 0.3
    with pytest.raises(ValueError, match="split_fractions"):
        run_baselines(cfg, prepared, output_dir=out)
    cfg.data.split.validation_fraction = 0.2
    cfg.data.split.test_fraction = 0.2

    (raw / "query.csv").write_text(
        (raw / "query.csv").read_text(encoding="utf-8") + "\nq99\tchanged\tClass",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="raw_fingerprint"):
        run_baselines(cfg, prepared, output_dir=out)


def test_incompatible_manifest_rejected_without_overwrite(tmp_path):
    raw = _write_split_fixture(tmp_path)
    processed = tmp_path / "processed"
    cfg = _wands_cfg(tmp_path, raw, processed)
    prepare_dataset(cfg)

    splits_path = processed / "request_splits.parquet"
    before = splits_path.read_bytes()

    cfg.general.seed = 7
    with pytest.raises(ValueError, match="manifest"):
        prepare_dataset(cfg)
    assert splits_path.read_bytes() == before


def test_wands_rejects_reversed_labels(tmp_path):
    raw = _write_split_fixture(tmp_path)
    cfg = _wands_cfg(tmp_path, raw, tmp_path / "processed")
    cfg.data.labels = {"Irrelevant": 2, "Partial": 1, "Exact": 0}
    with pytest.raises(ValueError, match="WANDS_LABELS|labels"):
        prepare_dataset(cfg)


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data" / "wands" / "raw" / "label.csv").exists(),
    reason="Локальные исходники WANDS недоступны",
)
def test_integration_wands_splits_and_debug_reference(tmp_path):
    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root / "reports" / "wands_reference.json").read_text(encoding="utf-8"))
    cfg = _wands_cfg(
        tmp_path,
        root / "data" / "wands" / "raw",
        tmp_path / "processed",
        source_mode="pinned",
    )

    prepared = prepare_dataset(cfg)
    summary = summarize_dataset(prepared)["summary"]
    for split_name in ("train", "validation", "test"):
        assert summary[split_name]["requests"] == reference["normal"][split_name]["requests"]
        assert summary[split_name]["judged_pairs"] == reference["normal"][split_name]["pairs"]

    manifest = json.loads((tmp_path / "processed" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["raw_sha256"] == reference["raw_sha256"]
    assert manifest["seed"] == reference["parameters"]["seed"]
    assert manifest["split_fractions"]["validation"] == reference["parameters"]["fractions"][1]

    cfg.general.debug = True
    debug_prepared = prepare_dataset(cfg)
    debug_summary = summarize_dataset(debug_prepared)["summary"]
    for split_name in ("train", "validation", "test"):
        assert debug_summary[split_name]["requests"] == reference["debug"][split_name]["requests"]
        assert debug_summary[split_name]["judged_pairs"] == reference["debug"][split_name]["pairs"]

    # старый manifest без source_mode совместим для pinned
    manifest_path = tmp_path / "processed" / "manifest.json"
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    stored.pop("source_mode", None)
    manifest_path.write_text(json.dumps(stored), encoding="utf-8")
    cfg.general.debug = False
    prepare_dataset(cfg)

    eda = wands_eda_summary(prepared.dataset)
    assert eda["labels"] == reference["dataset"]["labels"]
    assert eda["queries_with_exact"] == reference["dataset"]["queries_with_exact"]
    assert eda["queries_multiple_grades"] == reference["dataset"]["queries_with_multiple_grades"]
    assert eda["group_size_min"] == 1 and eda["group_size_max"] == 4329
    assert eda["missing"]["query_class"] == 6
    assert eda["missing"]["product_description"] == 6008
    assert eda["missing"]["rating_count"] == 9452
    assert eda["queries_only_partial"] == 24
    assert eda["queries_only_irrelevant"] == 1
