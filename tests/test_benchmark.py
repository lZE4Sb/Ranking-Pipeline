"""Проверки benchmark A (07b): фолды, адаптеры, OOF-отчёт, MLflow, пересчёт."""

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
from src.benchmark.folds import build_request_folds
from src.benchmark.models import (
    MODEL_REGISTRY,
    make_model_adapter,
    model_artifact_filename,
    safe_model_name,
)
from src.benchmark.pipeline import run_benchmark

QUERY_HEADER = "query_id\tquery\tquery_class"
PRODUCT_HEADER = (
    "product_id\tproduct_name\tproduct_class\tcategory hierarchy\t"
    "product_description\tproduct_features\trating_count\taverage_rating\treview_count"
)
LABEL_HEADER = "id\tquery_id\tproduct_id\tlabel"


def _write_fixture(root: Path, n_queries: int = 12):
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


def _benchmark_cfg(tmp_path: Path, *, n_queries: int = 12):
    raw = _write_fixture(tmp_path, n_queries=n_queries)
    cfg = load_config("configs/wands_benchmark.yaml")
    cfg.data.raw_dir = str(raw)
    cfg.data.processed_dir = str(tmp_path / "processed")
    cfg.data.source_mode = "local"
    cfg.benchmark.output_root = str(tmp_path / "benchmark")
    cfg.benchmark.run_id = "bench_test"
    cfg.benchmark.validation_reference_artifact = None
    cfg.benchmark.folds = 3
    cfg.benchmark.fold_seed = 42
    cfg.benchmark.catboost.iterations = 2
    cfg.benchmark.catboost.depth = 2
    cfg.benchmark.catboost.thread_count = 1
    cfg.benchmark.lightgbm.n_estimators = 2
    cfg.benchmark.lightgbm.num_leaves = 4
    cfg.benchmark.lightgbm.max_depth = 2
    cfg.benchmark.lightgbm.n_jobs = 1
    cfg.benchmark.mlflow.tracking_uri = (
        "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    )
    cfg.benchmark.mlflow.experiment_name = "bench_test_exp"
    cfg.benchmark.mlflow.artifact_location = str(tmp_path / "mlartifacts")
    return cfg


def test_folds_group_duplicates_and_determinism():
    requests = pl.DataFrame(
        {
            "request_id": ["a", "b", "c", "d", "e", "f"],
            "query_text": ["Red Shoes", "red shoes ", "blue hat", "blue hat", "green", "green"],
        }
    )
    folds, meta = build_request_folds(requests, n_folds=3, seed=42)
    by_id = dict(folds.select(["request_id", "fold"]).iter_rows())
    assert by_id["a"] == by_id["b"]
    assert by_id["c"] == by_id["d"]
    assert by_id["e"] == by_id["f"]
    assert meta["n_requests"] == 6
    assert meta["unique_groups"] == 3
    folds2, meta2 = build_request_folds(requests.reverse(), n_folds=3, seed=42)
    assert folds.equals(folds2)
    assert meta["fold_by_request_sha256"] == meta2["fold_by_request_sha256"]
    with pytest.raises(ValueError, match="not enough"):
        build_request_folds(requests.head(2), n_folds=3, seed=42)


def test_model_registry_fit_predict_save_load_all_five(tmp_path):
    cfg = _benchmark_cfg(tmp_path)
    frame = pl.DataFrame(
        {
            "request_id": ["q1", "q1", "q1", "q2", "q2", "q2"],
            "item_id": ["i1", "i2", "i3", "i1", "i2", "i3"],
            "label": [0, 1, 2, 2, 1, 0],
            "overlap": [0.0, 0.5, 1.0, 1.0, 0.5, 0.0],
            "query_coverage": [0.0, 0.5, 1.0, 1.0, 0.5, 0.0],
            "title_coverage": [0.0, 0.5, 1.0, 1.0, 0.5, 0.0],
            "jaccard": [0.0, 0.25, 0.5, 0.5, 0.25, 0.0],
            "n_query": [1.0] * 6,
            "n_title": [1.0] * 6,
        }
    )
    feature_names = [
        "overlap",
        "query_coverage",
        "title_coverage",
        "jaccard",
        "n_query",
        "n_title",
    ]
    holdout = frame.filter(pl.col("item_id") == "i2")
    for method in MODEL_REGISTRY:
        adapter = make_model_adapter(method, cfg)
        adapter.fit(frame, feature_names)
        scores = adapter.predict(holdout, feature_names)
        assert scores.shape == (holdout.height,)
        assert pl.Series(scores).is_finite().all()
        path = tmp_path / "models" / safe_model_name(method) / model_artifact_filename(method)
        adapter.save(path)
        loaded = make_model_adapter(method, cfg).load(path)
        reloaded = loaded.predict(holdout, feature_names)
        assert pl.Series(reloaded).is_finite().all()
        assert all(abs(a - b) < 1e-6 for a, b in zip(scores, reloaded))


def test_benchmark_all_evaluate_mlflow_and_protected_publish(tmp_path, monkeypatch):
    cfg = _benchmark_cfg(tmp_path)
    prepared = prepare_dataset(cfg)
    info = run_benchmark(cfg, prepared, stage="all")
    root = Path(info["output_dir"])
    assert (root / "metadata.json").is_file()
    for name in (
        "folds.parquet",
        "requests.parquet",
        "judgments.parquet",
        "candidates.parquet",
        "oof_summary.json",
        "oof_table.parquet",
        "oof_per_request.parquet",
        "fold_results.json",
        "fold_per_request.parquet",
        "bootstrap.json",
        "config.yaml",
    ):
        assert (root / name).is_file(), name
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    assert meta["test_used"] is False
    assert meta["validation"]["test_used"] is False
    assert meta["validation"]["previously_used"] is True
    assert "mlflow" in meta
    assert (root / "mlflow").exists() or meta["mlflow"]["parent_run_id"]
    for method in cfg.benchmark.models:
        safe = safe_model_name(method)
        assert (root / "predictions" / safe / "judged_pool.parquet").is_file()
        assert (root / "predictions" / safe / "full_catalog.parquet").is_file()
        assert (root / "models" / safe / "fold_0" / model_artifact_filename(method)).is_file()

    folds = pl.read_parquet(root / "folds.parquet")
    train_ids = set(prepared.request_splits.filter(pl.col("split") == "train")[ "request_id"].to_list())
    test_ids = set(prepared.request_splits.filter(pl.col("split") == "test")[ "request_id"].to_list())
    val_ids = set(prepared.request_splits.filter(pl.col("split") == "validation")[ "request_id"].to_list())
    assert set(folds["request_id"].to_list()) == train_ids
    assert not (set(folds["request_id"].to_list()) & (test_ids | val_ids))
    # Все фолды имеют одинаковую раскладку групп и не пересекаются.
    assert len(set(folds["fold"].to_list())) == cfg.benchmark.folds
    for fold in range(cfg.benchmark.folds):
        assert folds.filter(pl.col("fold") == fold).height > 0

    # MLflow: локальное хранилище, родительский запуск и дочерние по методам
    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=meta["mlflow"]["tracking_uri"])
    parent = client.get_run(meta["mlflow"]["parent_run_id"])
    assert parent.data.tags.get("mlflow.runName", "").startswith("benchmark_")
    assert len(meta["mlflow"]["child_runs"]) == len(cfg.benchmark.models)
    for method, run_id in meta["mlflow"]["child_runs"].items():
        child = client.get_run(run_id)
        assert child.data.params.get("method") == method
        assert child.data.params.get("params_json")

    report_files = [
        "oof_summary.json",
        "oof_table.parquet",
        "oof_per_request.parquet",
        "fold_results.json",
        "fold_per_request.parquet",
        "bootstrap.json",
        "validation/validation_summary.json",
        "validation/per_request.parquet",
    ]
    before = {f: (root / f).read_bytes() for f in report_files}
    predictions_before = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (root / "predictions").rglob("*.parquet")
    }

    # Повторная оценка из сохранённых прогнозов не вызывает fit/индекс.
    def _fail(*args, **kwargs):
        raise AssertionError("evaluate stage must not fit or build index")

    monkeypatch.setattr("src.benchmark.pipeline.prepare_benchmark_inputs", _fail)
    monkeypatch.setattr("src.benchmark.models.make_model_adapter", _fail)
    eval_info = run_benchmark(cfg, None, stage="evaluate")
    monkeypatch.undo()
    assert eval_info["output_dir"] == root
    after = {f: (root / f).read_bytes() for f in report_files}
    assert before == after
    predictions_after = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (root / "predictions").rglob("*.parquet")
    }
    assert predictions_before == predictions_after
    meta_after = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    assert meta_after["timings"]["evaluate_sec"] > 0

    # Повторный all с тем же run_id отклоняется до обучения и не трогает каталог.
    marker = root / "manual.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_benchmark(cfg, prepared, stage="all")
    assert marker.read_text(encoding="utf-8") == "keep"

    # evaluate в новом процессе по сохранённым прогнозам без исходных TSV
    cfg_path = tmp_path / "bench_cfg.yaml"
    OmegaConf.save(cfg, cfg_path)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "main",
            "--config",
            str(cfg_path),
            "--stage",
            "evaluate",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    after2 = {f: (root / f).read_bytes() for f in report_files}
    assert after == after2


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data" / "wands" / "raw" / "label.csv").exists(),
    reason="Локальные исходники WANDS недоступны",
)
def test_integration_benchmark_a_pilot_numbers(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cfg = load_config("configs/wands_benchmark.yaml")
    cfg.data.raw_dir = str(root / "data" / "wands" / "raw")
    cfg.benchmark.output_root = str(tmp_path / "benchmark")
    cfg.benchmark.run_id = "bench_integration"
    cfg.benchmark.mlflow.tracking_uri = (
        "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    )
    cfg.benchmark.mlflow.artifact_location = str(tmp_path / "mlartifacts")
    # reference artifact нужен только в локальной копии; если его нет, пропускаем его.
    ref_path = Path(str(cfg.benchmark.validation_reference_artifact))
    if not ref_path.exists():
        cfg.benchmark.validation_reference_artifact = None
    prepared = prepare_dataset(cfg)
    info = run_benchmark(cfg, prepared, stage="all")
    meta = info["metadata"]
    assert meta["test_used"] is False
    assert meta["empty_outputs"] == 2
    assert meta["pairlogit_stats"]["total_pairs"] == 41052487
    assert meta["pairlogit_stats"]["max_group_pairs"] == 5063111
    assert meta["pairlogit_stats"]["capped_sum"] == 1009860
    folds = pl.read_parquet(Path(info["output_dir"]) / "folds.parquet")
    assert folds.height == 288
    assert folds.group_by("fold").len().sort("fold")["len"].to_list() == [96, 96, 96]
    assert pl.read_parquet(Path(info["output_dir"]) / "candidates.parquet").height == 27315
    assert pl.read_parquet(Path(info["output_dir"]) / "judgments.parquet").height == 148754

    oof = {
        (row["protocol"], row["method"], row["metric"], row["k"]): row
        for row in info["records"]
    }
    expected = {
        ("judged_pool", "bm25", "ndcg", 10): (0.716510, 287),
        ("judged_pool", "QuerySoftMax", "ndcg", 10): (0.729802, 287),
        ("judged_pool", "RMSE", "ndcg", 10): (0.700776, 287),
        ("judged_pool", "PairLogit:max_pairs=5000", "ndcg", 10): (0.734846, 287),
        ("judged_pool", "rank_xendcg", "ndcg", 10): (0.714643, 287),
        ("judged_pool", "lambdarank", "ndcg", 10): (0.726095, 287),
        ("full_catalog", "bm25", "recall", 10): (0.242002, 227),
        ("full_catalog", "QuerySoftMax", "recall", 10): (0.185681, 227),
        ("full_catalog", "RMSE", "recall", 10): (0.179862, 227),
        ("full_catalog", "PairLogit:max_pairs=5000", "recall", 10): (0.206856, 227),
        ("full_catalog", "rank_xendcg", "recall", 10): (0.191739, 227),
        ("full_catalog", "lambdarank", "recall", 10): (0.191531, 227),
    }
    for key, (value, n_scored) in expected.items():
        row = oof[key]
        assert row["value"] == pytest.approx(value, abs=1e-6), key
        assert row["n_scored"] == n_scored, key
    assert oof[("full_catalog", "bm25", "judged", 10)]["n_scored"] == 286
    assert oof[("full_catalog", "bm25", "judged", 10)]["n_total"] == 288
    assert oof[("full_catalog", "PairLogit:max_pairs=5000", "mrr", 10)]["value"] == pytest.approx(0.617296, abs=1e-6)
    assert oof[("full_catalog", "PairLogit:max_pairs=5000", "judged", 10)]["value"] == pytest.approx(0.809091, abs=1e-6)
    assert oof[("judged_pool", "bm25", "ndcg", 10)]["n_total"] == 288
    assert info["bootstrap"]
    assert info["selection"]["full_catalog"]["method"] == "PairLogit:max_pairs=5000"
    assert info["selection"]["judged_pool"]["method"] == "PairLogit:max_pairs=5000"


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("benchmark.pairlogit_max_pairs", 1, "pairlogit_max_pairs"),
        ("benchmark.top_k", 5, "metrics.ks"),
        ("metrics.protocols.full_catalog", ["mrr"], "recall"),
        ("benchmark.lightgbm.objective", "regression", "model registry"),
    ],
)
def test_inconsistent_profile_is_rejected(tmp_path, key, value, message):
    from main import _validate_benchmark

    cfg = _benchmark_cfg(tmp_path)
    OmegaConf.update(cfg, key, value, merge=False)
    with pytest.raises(ValueError, match=message):
        _validate_benchmark(cfg)


@pytest.mark.parametrize("mismatch", ["debug", "split_id", "loss_function"])
def test_reference_checked_before_training(tmp_path, monkeypatch, mismatch):
    from types import SimpleNamespace
    from src.benchmark import pipeline

    cfg = _benchmark_cfg(tmp_path)
    prepared = prepare_dataset(cfg)
    cfg.benchmark.validation_reference_artifact = str(tmp_path)
    meta = {k: getattr(prepared, k) for k in (
        "adapter", "task", "debug", "split_id", "split_seed", "source_mode", "raw_fingerprint"
    )}
    meta["loss_function"] = "QuerySoftMax"
    meta[mismatch] = {"debug": True, "split_id": "other", "loss_function": "PairLogit"}[mismatch]
    loaded = SimpleNamespace(
        feature_schema_version="query_title_overlap_v1",
        metadata=meta,
        model=SimpleNamespace(get_param=lambda key: meta[key]),
    )
    monkeypatch.setattr(pipeline, "load_ranker_run", lambda path: loaded)
    monkeypatch.setattr(pipeline, "prepare_benchmark_inputs", lambda *a, **k: pytest.fail("late check"))
    with pytest.raises(ValueError, match="validation reference"):
        run_benchmark(cfg, prepared)


def test_evaluate_protects_validation_and_keeps_unjudged_requests(tmp_path):
    from dataclasses import replace

    cfg = _benchmark_cfg(tmp_path)
    cfg.benchmark.models = ["QuerySoftMax"]
    cfg.benchmark.folds = 2
    prepared = prepare_dataset(cfg)
    # Запрос без оценок тоже должен сохраниться в знаменателе при evaluate.
    ids = prepared.request_splits.filter(pl.col("split") == "validation")["request_id"]
    prepared = replace(prepared, judgments=prepared.judgments.filter(pl.col("request_id") != ids[0]))
    info = run_benchmark(cfg, prepared)
    root = info["output_dir"]
    assert pl.read_parquet(root / "validation/requests.parquet").height == len(ids)
    assert json.loads((root / "oof_summary.json").read_text(encoding="utf-8"))["metadata"]["scope"] == "train_oof_2fold"
    result = run_benchmark(cfg, stage="evaluate")
    assert result["validation"]["records"] == info["validation"]["records"]
    assert all(r["n_total"] == len(ids) for r in result["validation"]["records"])
    report = root / "validation/validation_summary.json"
    before = report.read_bytes()
    meta = (root / "metadata.json").read_bytes()
    cfg.general.seed += 1
    with pytest.raises(ValueError, match="config differs"):
        run_benchmark(cfg, stage="evaluate")
    cfg.general.seed -= 1
    for name in (
        "validation/predictions_full_catalog.parquet",
        "validation/predictions_judged_pool.parquet",
        "validation/requests.parquet",
        "validation/judgments.parquet",
        "validation/metadata.json",
        "requests.parquet",
    ):
        path = root / name
        original = path.read_bytes()
        if name.startswith("validation/predictions"):
            pl.read_parquet(path).with_columns((-pl.col("score")).alias("score")).write_parquet(path)
        elif name == "requests.parquet":
            pl.read_parquet(path).head(1).write_parquet(path)
        else:
            path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="checksum"):
            run_benchmark(cfg, stage="evaluate")
        path.unlink()
        with pytest.raises(FileNotFoundError):
            run_benchmark(cfg, stage="evaluate")
        path.write_bytes(original)
        assert report.read_bytes() == before
        assert (root / "metadata.json").read_bytes() == meta
