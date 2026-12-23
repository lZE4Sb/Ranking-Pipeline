"""Проверки обучения и предсказания CatBoostRanker."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from main import (
    _build_comparison_table,
    load_config,
    prepare_dataset,
    run_ranker_experiment,
)
from src.features import (
    FEATURE_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    TOKENIZATION_SCHEME,
    build_features,
)
from src.metrics import evaluate_protocol
from src.ranking import (
    attach_labels_exact,
    extract_feature_matrix,
    fit_catboost_ranker,
    load_ranker_run,
    predict_loaded_ranker,
    predict_ranker,
    prepare_training_set,
    save_ranker_run,
    validate_contiguous_groups,
    validate_feature_names,
)


def _tiny_data():
    requests = pl.DataFrame(
        {
            "request_id": ["q1", "q2", "q3"],
            "query_text": ["red shoes", "blue jacket", "green hat"],
        }
    )
    catalog = pl.DataFrame(
        {
            "item_id": ["i1", "i2", "i3", "i4"],
            "title": [
                "red shoes",
                "blue jacket",
                "green hat",
                "red shoes blue",
            ],
        }
    )
    keys = pl.DataFrame(
        {
            "request_id": ["q1", "q1", "q1", "q2", "q2", "q3", "q3"],
            "item_id": ["i1", "i2", "i4", "i2", "i3", "i1", "i3"],
        }
    )
    judgments = pl.DataFrame(
        {
            "request_id": ["q1", "q1", "q1", "q2", "q2", "q3", "q3"],
            "item_id": ["i1", "i2", "i4", "i2", "i3", "i1", "i3"],
            "label": [2, 1, 0, 1, 1, 0, 2],
        }
    )
    features = build_features(keys, requests, catalog)
    return keys, requests, catalog, judgments, features


def _model_cfg(iterations=2, depth=2, thread_count=1):
    return OmegaConf.create(
        {
            "name": "catboost_ranker",
            "loss_function": "QuerySoftMax",
            "iterations": iterations,
            "depth": depth,
            "learning_rate": 0.1,
            "random_seed": 42,
            "task_type": "CPU",
            "thread_count": thread_count,
            "drop_constant_train_groups": True,
        }
    )


def test_prepare_training_set_filters_constant_groups_only_when_enabled():
    _, _, _, judgments, features = _tiny_data()
    filtered = prepare_training_set(
        features,
        judgments,
        feature_names=FEATURE_COLUMNS,
        drop_constant_groups=True,
    )
    assert filtered.rows_before == 7
    assert filtered.rows_after == 5
    assert filtered.groups_before == 3
    assert filtered.groups_after == 2
    assert set(filtered.features["request_id"].to_list()) == {"q1", "q3"}
    assert filtered.features.columns == ["request_id", "item_id", *FEATURE_COLUMNS]
    assert filtered.labels.shape == (5,)

    unfiltered = prepare_training_set(
        features,
        judgments,
        feature_names=FEATURE_COLUMNS,
        drop_constant_groups=False,
    )
    assert unfiltered.rows_after == 7
    assert unfiltered.groups_after == 3


def test_label_join_checks_one_to_one_and_row_counts():
    keys, _, _, judgments, features = _tiny_data()
    with pytest.raises(ValueError, match="row count"):
        attach_labels_exact(features.head(6), judgments)

    missing_pair = judgments.with_columns(
        pl.when((pl.col("request_id") == "q1") & (pl.col("item_id") == "i1"))
        .then(pl.lit("iX"))
        .otherwise(pl.col("item_id"))
        .alias("item_id")
    )
    with pytest.raises(ValueError, match="missing|absent"):
        attach_labels_exact(features, missing_pair)

    with_label_feature = features.with_columns(pl.lit(0).alias("label"))
    with pytest.raises(ValueError, match="label"):
        attach_labels_exact(with_label_feature, judgments)

    duplicate_judg = judgments.vstack(judgments.head(1))
    with pytest.raises(ValueError, match="unique"):
        attach_labels_exact(features, duplicate_judg)


def test_feature_names_guard_and_feature_value_validation():
    _, _, _, judgments, features = _tiny_data()

    for bad_names, match in [
        ([], "non-empty"),
        (["overlap", "overlap"], "unique"),
        (["overlap", "label"], "forbidden"),
        (["request_id"], "forbidden"),
        (["split"], "forbidden"),
        (["overlap", "unknown_feature"], "outside"),
    ]:
        with pytest.raises(ValueError, match=match):
            validate_feature_names(bad_names)
        with pytest.raises(ValueError, match=match):
            prepare_training_set(
                features,
                judgments,
                feature_names=bad_names,
                drop_constant_groups=False,
            )

    with_label = features.with_columns(pl.lit(0).alias("label"))
    with pytest.raises(ValueError, match="label"):
        prepare_training_set(
            with_label,
            judgments,
            feature_names=["overlap"],
            drop_constant_groups=False,
        )

    null_feature = features.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(None)
        .otherwise(pl.col("overlap"))
        .alias("overlap")
    )
    with pytest.raises(ValueError, match="nulls"):
        prepare_training_set(
            null_feature,
            judgments,
            feature_names=FEATURE_COLUMNS,
            drop_constant_groups=False,
        )

    for bad_value in (float("nan"), float("inf"), float("-inf")):
        bad = features.with_columns(
            pl.Series(
                "overlap",
                [bad_value, *features["overlap"].to_list()[1:]],
                dtype=pl.Float32,
            )
        )
        with pytest.raises(ValueError, match="NaN or infinite"):
            extract_feature_matrix(bad, FEATURE_COLUMNS)
        with pytest.raises(ValueError, match="NaN or infinite"):
            predict_ranker(
                fit_catboost_ranker(
                    prepare_training_set(
                        features,
                        judgments,
                        feature_names=FEATURE_COLUMNS,
                        drop_constant_groups=False,
                    ),
                    _model_cfg(),
                ),
                bad,
                FEATURE_COLUMNS,
            )

    string_feature = features.with_columns(pl.col("overlap").cast(pl.String))
    with pytest.raises(TypeError, match="numeric"):
        extract_feature_matrix(string_feature, FEATURE_COLUMNS)


def test_training_set_rejects_empty_train_after_filter():
    _, _, _, _, features = _tiny_data()
    constant_judgments = pl.DataFrame(
        {
            "request_id": ["q1", "q2", "q3"],
            "item_id": ["i1", "i2", "i3"],
            "label": [1, 1, 1],
        }
    )
    keys = constant_judgments.select(["request_id", "item_id"])
    single_features = features.join(keys, on=["request_id", "item_id"], how="semi")
    with pytest.raises(ValueError, match="empty"):
        prepare_training_set(
            single_features,
            constant_judgments,
            feature_names=FEATURE_COLUMNS,
            drop_constant_groups=True,
        )


def test_comparison_marks_excluded_zero_idcg_group():
    judgments = pl.DataFrame(
        {"request_id": ["z", "z"], "item_id": ["a", "b"], "label": [0, 0]}
    )
    predictions = pl.DataFrame(
        {"request_id": ["z", "z"], "item_id": ["a", "b"], "score": [2.0, 1.0]}
    )
    result = evaluate_protocol(
        "judged_pool",
        ["z"],
        predictions,
        judgments,
        k=2,
        min_label=1,
        metrics=["ndcg"],
    )
    full_results = {
        method: evaluate_protocol(
            "judged_pool",
            ["z"],
            predictions,
            judgments,
            k=2,
            min_label=1,
            metrics=["ndcg"],
        )
        for method in ("constant", "random", "coverage", "catboost")
    }
    assert result["ndcg"].exclusions == {"zero_idcg": 1}
    requests = pl.DataFrame({"request_id": ["z"], "query_text": ["q"]})
    table = _build_comparison_table(full_results, requests, 2)
    row = table.to_dicts()[0]
    assert row["direction"] == "excluded"
    assert row["excluded_reason"] == "zero_idcg"
    assert row["status"] == "zero_idcg"
    assert row["delta_vs_coverage"] is None


def test_training_set_sorted_and_groups_contiguous():
    _, _, _, judgments, features = _tiny_data()
    training = prepare_training_set(
        features.reverse(),
        judgments.reverse(),
        feature_names=FEATURE_COLUMNS,
        drop_constant_groups=True,
    )
    keys = list(zip(training.features["request_id"], training.features["item_id"]))
    assert keys == sorted(keys)
    validate_contiguous_groups(training.group_ids)
    with pytest.raises(ValueError, match="contiguous"):
        validate_contiguous_groups(["q1", "q2", "q1"])


def test_fit_predict_and_feature_order_invariance():
    _, _, _, judgments, features = _tiny_data()
    training = prepare_training_set(
        features,
        judgments,
        feature_names=FEATURE_COLUMNS,
        drop_constant_groups=False,
    )
    model = fit_catboost_ranker(training, _model_cfg())
    predictions = predict_ranker(model, features, FEATURE_COLUMNS)
    assert predictions.columns == ["request_id", "item_id", "score"]
    assert predictions.height == features.height
    assert np.isfinite(predictions["score"].to_numpy()).all()

    shuffled = features.select(
        ["item_id", *list(reversed(FEATURE_COLUMNS)), "request_id"]
    ).reverse()
    second = predict_ranker(model, shuffled, FEATURE_COLUMNS)
    assert predictions.equals(second)

    with pytest.raises(ValueError, match="missing required feature columns"):
        predict_ranker(model, features.drop("query_coverage"), FEATURE_COLUMNS)

    with pytest.raises(ValueError, match="non-empty"):
        extract_feature_matrix(features, [])


def _write_tiny_wands(root: Path, n_queries: int = 6):
    raw = root / "raw"
    raw.mkdir(parents=True)
    query_header = "query_id\tquery\tquery_class"
    product_header = (
        "product_id\tproduct_name\tproduct_class\tcategory hierarchy\t"
        "product_description\tproduct_features\trating_count\taverage_rating\treview_count"
    )
    label_header = "id\tquery_id\tproduct_id\tlabel"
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
    (raw / "query.csv").write_text("\n".join([query_header, *queries]) + "\n", encoding="utf-8")
    (raw / "product.csv").write_text(
        "\n".join([product_header, *products]) + "\n", encoding="utf-8"
    )
    (raw / "label.csv").write_text("\n".join([label_header, *labels]) + "\n", encoding="utf-8")
    return raw


def _tiny_ranker_cfg(tmp_path: Path):
    cfg = load_config("configs/wands_ranker.yaml")
    cfg.data.raw_dir = str(tmp_path / "raw")
    cfg.data.processed_dir = str(tmp_path / "processed")
    cfg.data.source_mode = "local"
    cfg.model.iterations = 2
    cfg.model.depth = 2
    cfg.model.thread_count = 1
    return cfg


def test_save_and_reload_ranker_artifacts_in_new_process(tmp_path):
    root = Path(__file__).resolve().parents[1]
    _write_tiny_wands(tmp_path)
    cfg = _tiny_ranker_cfg(tmp_path)
    prepared = prepare_dataset(cfg)
    experiment = run_ranker_experiment(cfg, prepared)

    artifact_dir = tmp_path / "artifacts"
    save_ranker_run(experiment, cfg, artifact_dir)
    expected_files = {
        "model.cbm",
        "feature_schema.json",
        "metadata.json",
        "config.yaml",
        "predictions.parquet",
        "summary.json",
        "per_request.parquet",
    }
    assert expected_files <= {p.name for p in artifact_dir.iterdir()}

    metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    for key in (
        "adapter",
        "task",
        "debug",
        "split_seed",
        "split_id",
        "model_name",
        "loss_function",
        "random_seed",
        "tokenization_scheme",
        "feature_schema_version",
        "library_versions",
        "training_stats",
    ):
        assert key in metadata
    assert metadata["split_id"] == prepared.split_id
    assert metadata["tokenization_scheme"] == TOKENIZATION_SCHEME
    assert metadata["feature_schema_version"] == FEATURE_SCHEMA_VERSION

    schema = json.loads((artifact_dir / "feature_schema.json").read_text(encoding="utf-8"))
    assert schema["feature_names"] == FEATURE_COLUMNS

    saved = pl.read_parquet(artifact_dir / "predictions.parquet").sort(
        ["request_id", "item_id"]
    )
    summary_payload = json.loads((artifact_dir / "summary.json").read_text(encoding="utf-8"))
    assert set(summary_payload) == {"metadata", "training_stats", "summary", "comparison"}
    per_request = pl.read_parquet(artifact_dir / "per_request.parquet")
    assert {"delta_vs_coverage", "direction"} <= set(per_request.columns)

    # те же пары без label в новом процессе
    features_path = tmp_path / "validation_features.parquet"
    experiment["val_features"].write_parquet(features_path)
    out_path = tmp_path / "reproduced.parquet"
    script = (
        "import polars as pl\n"
        "from src.ranking import load_ranker_run, predict_loaded_ranker\n"
        f"loaded = load_ranker_run(r'{artifact_dir}')\n"
        f"features = pl.read_parquet(r'{features_path}')\n"
        "preds = predict_loaded_ranker(loaded, features)\n"
        f"preds.write_parquet(r'{out_path}')\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, cwd=root)
    reproduced = pl.read_parquet(out_path).sort(["request_id", "item_id"])
    assert reproduced.select(["request_id", "item_id"]).equals(
        saved.select(["request_id", "item_id"])
    )
    np.testing.assert_allclose(reproduced["score"].to_numpy(), saved["score"].to_numpy())

    # перестановка строк и колонок после загрузки
    loaded = load_ranker_run(artifact_dir)
    shuffled = experiment["val_features"].select(
        ["item_id", *list(reversed(FEATURE_COLUMNS)), "request_id"]
    ).reverse()
    reordered = predict_loaded_ranker(loaded, shuffled)
    assert reordered.equals(saved)

    with pytest.raises(ValueError, match="missing required feature columns"):
        predict_loaded_ranker(loaded, experiment["val_features"].drop("query_coverage"))


def _tiny_artifact(tmp_path: Path):
    _write_tiny_wands(tmp_path)
    cfg = _tiny_ranker_cfg(tmp_path)
    prepared = prepare_dataset(cfg)
    experiment = run_ranker_experiment(cfg, prepared)
    artifact_dir = tmp_path / "artifacts"
    save_ranker_run(experiment, cfg, artifact_dir)
    return artifact_dir, experiment


def test_artifact_consistency_checks_and_legacy_warning(tmp_path):
    artifact_dir, experiment = _tiny_artifact(tmp_path)
    metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    assert set(metadata["artifact_sha256"]) == {
        "model.cbm",
        "feature_schema.json",
        "config.yaml",
    }
    features = experiment["val_features"]
    expected = predict_loaded_ranker(load_ranker_run(artifact_dir), features)

    legacy = tmp_path / "legacy"
    shutil.copytree(artifact_dir, legacy)
    meta_path = legacy / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("artifact_sha256")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="artifact_sha256"):
        loaded = load_ranker_run(legacy)
    assert predict_loaded_ranker(loaded, features).equals(expected)

    tampered = tmp_path / "tampered"
    shutil.copytree(artifact_dir, tampered)
    model_path = tampered / "model.cbm"
    model_path.write_bytes(model_path.read_bytes() + b"X")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_ranker_run(tampered)

    swapped = tmp_path / "swapped"
    shutil.copytree(artifact_dir, swapped)
    schema_path = swapped / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    reversed_names = list(reversed(schema["feature_names"]))
    schema["feature_names"] = reversed_names
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    meta_path = swapped / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["artifact_sha256"]["feature_schema.json"] = hashlib.sha256(
        schema_path.read_bytes()
    ).hexdigest()
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="feature names mismatch"):
        load_ranker_run(swapped)

    swapped2 = tmp_path / "swapped2"
    shutil.copytree(artifact_dir, swapped2)
    schema_path = swapped2 / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    reversed_names = list(reversed(schema["feature_names"]))
    schema["feature_names"] = reversed_names
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    meta_path = swapped2 / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["feature_names"] = reversed_names
    meta["artifact_sha256"]["feature_schema.json"] = hashlib.sha256(
        schema_path.read_bytes()
    ).hexdigest()
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="feature names mismatch"):
        load_ranker_run(swapped2)

    meta_only = tmp_path / "meta_only"
    shutil.copytree(artifact_dir, meta_only)
    meta_path = meta_only / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["feature_names"] = list(reversed(meta["feature_names"]))
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="feature names mismatch"):
        load_ranker_run(meta_only)


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data" / "wands" / "raw" / "label.csv").exists(),
    reason="Локальные исходники WANDS недоступны",
)
def test_integration_wands_ranker_reference(tmp_path):
    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root / "reports" / "wands_reference.json").read_text(encoding="utf-8"))
    cfg = load_config("configs/wands_ranker.yaml")
    cfg.data.raw_dir = str(root / "data" / "wands" / "raw")
    cfg.data.processed_dir = str(tmp_path / "processed")
    cfg.data.source_mode = "pinned"

    prepared = prepare_dataset(cfg)
    experiment = run_ranker_experiment(cfg, prepared)
    stats = experiment["training_stats"]
    assert stats["train_feature_rows"] == 148754
    assert stats["rows_before"] == 148754
    assert stats["rows_after"] == 148100
    assert stats["groups_before"] == 288
    assert stats["groups_after"] == 275
    assert stats["dropped_groups"] == 13
    assert stats["validation_rows"] == 43403
    assert stats["validation_groups"] == 96
    assert stats["distinct_grade_validation_queries"] == 90

    full = {
        row["method"]: row["value"]
        for row in experiment["summary_records"]
        if row["slice"] == "validation_full" and row["metric"] == "ndcg"
    }
    assert full["constant"] == pytest.approx(
        reference["normal"]["validation"]["constant_ndcg_at_10"], abs=1e-6
    )
    assert full["random"] == pytest.approx(
        reference["normal"]["validation"]["random_ndcg_at_10"], abs=1e-6
    )
    assert full["coverage"] == pytest.approx(0.68310416, abs=1e-6)
    assert full["catboost"] == pytest.approx(0.72537245, abs=1e-6)

    counts = experiment["comparison"]["10"]
    assert counts["improved"] == 37
    assert counts["unchanged"] == 34
    assert counts["degraded"] == 25


def test_schema_error_preserves_previous_model(tmp_path):
    artifact, experiment = _tiny_artifact(tmp_path)
    path = artifact / "model.cbm"
    before = path.read_bytes()

    class ShouldNotSave:
        def save_model(self, target):
            pytest.fail("save_model before schema check")

    invalid = dict(experiment, model=ShouldNotSave(), feature_names=["label"])
    with pytest.raises(ValueError, match="registered schema"):
        save_ranker_run(invalid, None, artifact)
    assert path.read_bytes() == before
