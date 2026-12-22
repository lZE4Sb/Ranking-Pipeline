"""Проверки эксперимента 07a: схемы v1/v2, сравнение и повтор стадии rank."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from omegaconf import OmegaConf

from main import load_config, prepare_dataset
from src.experiments import build_features_for_schema, run_feature_experiment
from src.features import (
    FEATURE_COLUMNS_V1,
    FEATURE_COLUMNS_V2,
    FEATURE_SCHEMA_VERSION_V2,
    add_bm25_score,
    build_features,
    schema_columns,
    schema_version,
)

QUERY_HEADER = "query_id\tquery\tquery_class"
PRODUCT_HEADER = (
    "product_id\tproduct_name\tproduct_class\tcategory hierarchy\t"
    "product_description\tproduct_features\trating_count\taverage_rating\treview_count"
)
LABEL_HEADER = "id\tquery_id\tproduct_id\tlabel"


def _write_fixture(root: Path, n_queries: int = 8):
    raw = root / "raw"
    raw.mkdir(parents=True)
    queries = [f"q{i}\tphrase {i}\tClass{i}" for i in range(n_queries)]
    products = []
    labels = []
    for i in range(n_queries):
        products.append(
            f"p{i}a\tphrase {i} one\tClass\tCat / Sub\tdesc\tfeat\t1.0\t4.0\t1.0"
        )
        products.append(
            f"p{i}b\tother title {i}\tClass\tCat / Sub\tdesc\tfeat\t1.0\t4.0\t1.0"
        )
        labels.append(f"a{i}\tq{i}\tp{i}a\tExact")
        labels.append(f"b{i}\tq{i}\tp{i}b\tPartial")
    (raw / "query.csv").write_text("\n".join([QUERY_HEADER, *queries]) + "\n", encoding="utf-8")
    (raw / "product.csv").write_text(
        "\n".join([PRODUCT_HEADER, *products]) + "\n", encoding="utf-8"
    )
    (raw / "label.csv").write_text("\n".join([LABEL_HEADER, *labels]) + "\n", encoding="utf-8")
    return raw


def _tiny_cfg(tmp_path: Path):
    raw = _write_fixture(tmp_path)
    cfg = load_config("configs/wands_features.yaml")
    cfg.data.raw_dir = str(raw)
    cfg.data.processed_dir = str(tmp_path / "processed")
    cfg.data.source_mode = "local"
    cfg.model.iterations = 2
    cfg.model.depth = 2
    cfg.model.thread_count = 1
    cfg.feature_experiment.output_root = str(tmp_path / "features")
    return cfg


def test_feature_schemas_and_v2_requires_verified_scores():
    assert tuple(schema_columns("v1")) == tuple(FEATURE_COLUMNS_V1)
    assert tuple(schema_columns("v2")) == tuple(FEATURE_COLUMNS_V2)
    assert schema_columns("v2")[-1] == "bm25_score"
    assert schema_version("v2") == FEATURE_SCHEMA_VERSION_V2

    requests = pl.DataFrame({"request_id": ["q1"], "query_text": ["red shoes"]})
    catalog = pl.DataFrame({"item_id": ["i1"], "title": ["red shoes"]})
    keys = pl.DataFrame({"request_id": ["q1"], "item_id": ["i1"]})
    base = build_features(keys, requests, catalog)

    with pytest.raises(ValueError, match="verified bm25_score|index"):
        build_features_for_schema("v2", keys, requests, catalog)

    scores = pl.DataFrame({"request_id": ["q1"], "item_id": ["i1"], "score": [0.5]})
    v2 = build_features_for_schema("v2", keys, requests, catalog, bm25_scores=scores)
    assert v2.columns == ["request_id", "item_id", *FEATURE_COLUMNS_V2]
    assert v2.schema["bm25_score"] == pl.Float32

    missing = pl.DataFrame(
        {
            "request_id": ["q1", "q2"],
            "item_id": ["i1", "i2"],
            "score": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="missing|verified|extra"):
        add_bm25_score(base, missing)

    zero_score = scores.with_columns(pl.lit(0.0).alias("score"))
    explicit_zero = add_bm25_score(base, zero_score)
    assert explicit_zero["bm25_score"][0] == pytest.approx(0.0)


def test_feature_experiment_all_rank_in_new_process_and_guards(tmp_path, monkeypatch):
    cfg = _tiny_cfg(tmp_path)
    prepared = prepare_dataset(cfg)
    info = run_feature_experiment(cfg, prepared, stage="all")
    root = Path(info["output_dir"])
    assert (root / "metadata.json").is_file()
    for rel in (
        "judged_pool/summary.json",
        "judged_pool/per_request.parquet",
        "full_catalog/summary.json",
        "full_catalog/per_request.parquet",
        "differences_per_request.parquet",
        "comparison_summary.json",
        "requests.parquet",
        "catalog_texts.parquet",
        "candidates.parquet",
        "judged_pool_bm25_scores.parquet",
        "validation_judgments.parquet",
    ):
        assert (root / rel).is_file(), rel
    for version in ("v1", "v2"):
        vdir = root / version
        for name in (
            "model.cbm",
            "feature_schema.json",
            "metadata.json",
            "config.yaml",
            "predictions_judged_pool.parquet",
            "predictions_candidates.parquet",
        ):
            assert (vdir / name).is_file(), f"{version}/{name}"
        vmeta = json.loads((vdir / "metadata.json").read_text(encoding="utf-8"))
        assert vmeta["feature_schema_version"] == schema_version(version)
        assert vmeta["feature_names"] == list(schema_columns(version))

    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    assert meta["feature_versions"] == ["v1", "v2"]
    assert meta["matrix_sizes"]["candidates_v2"][1] == 7
    assert meta["matrix_sizes"]["validation_judged_v2"][1] == 7

    preds_before = {
        version: pl.read_parquet(
            root / version / "predictions_judged_pool.parquet"
        ).sort(["request_id", "item_id"])
        for version in ("v1", "v2")
    }
    cand_before = {
        version: pl.read_parquet(
            root / version / "predictions_candidates.parquet"
        ).sort(["request_id", "item_id"])
        for version in ("v1", "v2")
    }
    summary_before = json.loads(
        (root / "judged_pool" / "summary.json").read_text(encoding="utf-8")
    )

    # Повтор rank в новом процессе читает только сохранённые файлы/модели.
    cfg_path = tmp_path / "features_cfg.yaml"
    OmegaConf.save(cfg, cfg_path)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    subprocess.run(
        [
            sys.executable,
            "-m",
            "main",
            "--config",
            str(cfg_path),
            "--stage",
            "rank",
        ],
        check=True,
        cwd=tmp_path,
        env=env,
    )
    for version in ("v1", "v2"):
        after = pl.read_parquet(
            root / version / "predictions_judged_pool.parquet"
        ).sort(["request_id", "item_id"])
        assert after.equals(preds_before[version])
        after_cand = pl.read_parquet(
            root / version / "predictions_candidates.parquet"
        ).sort(["request_id", "item_id"])
        assert after_cand.equals(cand_before[version])
    summary_after = json.loads(
        (root / "judged_pool" / "summary.json").read_text(encoding="utf-8")
    )
    assert summary_after == summary_before

    # stage rank не строит индекс и не обучает модель
    def _fail(*args, **kwargs):
        raise AssertionError("rank must not build index or fit model")

    monkeypatch.setattr("src.experiments.build_index", _fail)
    monkeypatch.setattr("src.experiments.fit_catboost_ranker", _fail)
    run_feature_experiment(cfg, None, stage="rank")
    monkeypatch.undo()

    # несовместимые параметры/повреждённые входы отклоняются
    bad_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad_cfg.retrieval.b = 0.0
    with pytest.raises(ValueError, match="retrieval"):
        run_feature_experiment(bad_cfg, None, stage="rank")

    bad_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad_cfg.model.random_seed = 7
    with pytest.raises(ValueError, match="model"):
        run_feature_experiment(bad_cfg, None, stage="rank")

    req_path = root / "requests.parquet"
    original = req_path.read_bytes()
    try:
        frame = pl.read_parquet(req_path)
        frame.with_columns(pl.lit("changed").alias("query_text")).write_parquet(req_path)
        with pytest.raises(ValueError, match="checksum"):
            run_feature_experiment(cfg, None, stage="rank")
    finally:
        req_path.write_bytes(original)


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data" / "wands" / "raw" / "label.csv").exists(),
    reason="Локальные исходники WANDS недоступны",
)
def test_integration_wands_v1_v2_pilot_numbers(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cfg = load_config("configs/wands_features.yaml")
    cfg.data.raw_dir = str(root / "data" / "wands" / "raw")
    cfg.feature_experiment.output_root = str(tmp_path / "features")
    prepared = prepare_dataset(cfg)
    info = run_feature_experiment(cfg, prepared, stage="all")
    meta = info["metadata"]
    assert meta["matrix_sizes"]["train_v1_after_filter"] == [148100, 6]
    assert meta["matrix_sizes"]["train_v2_after_filter"] == [148100, 7]
    assert meta["matrix_sizes"]["validation_judged_v1"] == [43403, 6]
    assert meta["matrix_sizes"]["validation_judged_v2"] == [43403, 7]
    assert meta["matrix_sizes"]["candidates_v1"] == [9401, 6]
    assert meta["matrix_sizes"]["candidates_v2"] == [9401, 7]
    assert meta["training_stats"]["v1"]["groups_after"] == 275
    assert meta["training_stats"]["v2"]["groups_after"] == 275

    values = {
        (row["protocol"], row["method"], row["metric"], row["k"]): row["value"]
        for row in info["records"]
    }
    assert values[("judged_pool", "bm25", "ndcg", 10)] == pytest.approx(0.713085, abs=1e-6)
    assert values[("judged_pool", "v1", "ndcg", 10)] == pytest.approx(0.725372, abs=1e-6)
    assert values[("judged_pool", "v2", "ndcg", 10)] == pytest.approx(0.716746, abs=1e-6)
    assert values[("full_catalog", "v1", "recall", 10)] == pytest.approx(0.204881, abs=1e-6)
    assert values[("full_catalog", "v2", "recall", 10)] == pytest.approx(0.203640, abs=1e-6)
    assert values[("full_catalog", "v1", "mrr", 10)] == pytest.approx(0.579386, abs=1e-6)
    assert values[("full_catalog", "v2", "mrr", 10)] == pytest.approx(0.542763, abs=1e-6)
    assert values[("full_catalog", "v1", "judged", 10)] == pytest.approx(0.744792, abs=1e-6)
    assert values[("full_catalog", "v2", "judged", 10)] == pytest.approx(0.714583, abs=1e-6)
