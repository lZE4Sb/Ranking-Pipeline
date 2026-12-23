"""Тесты персонального ранжирования personal_v1 и CatBoost (12b)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf
from scipy.sparse import csr_matrix

from src.features import FEATURE_COLUMNS_PERSONAL_V1
from src.personal.als import ALSModel
from src.personal.features import (
    PERSONAL_FEATURE_COLUMNS,
    PERSONAL_SCHEMA_VERSION,
    build_personal_features,
)
from src.personal.pipeline import RANKED_CANDIDATE_COLUMNS, run_personal
from src.ranking import (
    fit_catboost_ranker,
    load_ranker_run,
    predict_loaded_ranker,
    prepare_training_set,
    save_ranker_run,
    validate_feature_names,
)
from src.retailrocket.io import cutoff_ms
from src.retailrocket.pipeline import run_retailrocket
from tests.test_retailrocket import T, _cfg as _rr_cfg, _personal_events, _write_csv
from tests.test_personal import _pcfg, _slice


def _model_cfg():
    return OmegaConf.create(
        {
            "loss_function": "QuerySoftMax",
            "iterations": 10,
            "depth": 2,
            "learning_rate": 0.1,
            "random_seed": 42,
            "task_type": "CPU",
            "thread_count": 2,
        }
    )


def _two_train_slices(tmp_path: Path):
    from datetime import datetime, timezone

    t2 = cutoff_ms(datetime(2015, 8, 4, tzinfo=timezone.utc))
    events = list(_personal_events()) + [
        ("u2", "iNew", "view", t2 + 3_600_000),
        ("u2", "iNew2", "addtocart", t2 + 7_200_000),
        ("u_late", "i_late", "view", t2 + 7 * 86_400_000),
    ]
    raw = _write_csv(tmp_path / "events_two.csv", events)
    slices = []
    for rid, iso in (
        ("rr_03", "2015-08-03T00:00:00Z"),
        ("rr_04", "2015-08-04T00:00:00Z"),
    ):
        cfg = _rr_cfg(tmp_path, raw, "personal", run_id=rid, cutoff_utc=iso)
        cfg.retailrocket.target_days = 7
        run_retailrocket(cfg, stage="prepare")
        slices.append(
            {
                "slice_dir": str(tmp_path / "out" / "personal" / "full" / rid),
                "split": "train",
                "cutoff_utc": iso,
            }
        )
    return slices


def test_personal_v1_schema_strict_training_and_artifact_roundtrip(tmp_path):
    assert tuple(PERSONAL_FEATURE_COLUMNS) == tuple(FEATURE_COLUMNS_PERSONAL_V1)
    assert validate_feature_names(
        PERSONAL_FEATURE_COLUMNS, feature_schema_version=PERSONAL_SCHEMA_VERSION
    ) == tuple(PERSONAL_FEATURE_COLUMNS)
    for bad in (["overlap"], [*PERSONAL_FEATURE_COLUMNS, "bm25_score"]):
        with pytest.raises(ValueError, match="outside allowed"):
            validate_feature_names(
                bad, feature_schema_version=PERSONAL_SCHEMA_VERSION
            )
    features = pl.DataFrame(
        [
            {
                "request_id": "q1" if j < 2 else "q2",
                "item_id": f"i{j}",
                **{name: float(j + 1) for name in PERSONAL_FEATURE_COLUMNS},
            }
            for j in range(4)
        ]
    )
    labels = features.select(
        ["request_id", "item_id"]
    ).with_columns(pl.Series("label", [1, 0, 0, 1], dtype=pl.Int64))
    training = prepare_training_set(
        features.reverse(),
        labels.reverse(),
        feature_names=PERSONAL_FEATURE_COLUMNS,
        drop_constant_groups=True,
        feature_schema_version=PERSONAL_SCHEMA_VERSION,
        preserve_row_order=True,
    )
    assert training.groups_after == 2
    assert training.features["request_id"].to_list() == ["q2", "q2", "q1", "q1"]
    model = fit_catboost_ranker(
        training, _model_cfg(), feature_schema_version=PERSONAL_SCHEMA_VERSION
    )
    experiment = {
        "model": model,
        "feature_names": list(PERSONAL_FEATURE_COLUMNS),
        "feature_schema_version": PERSONAL_SCHEMA_VERSION,
        "metadata": {"source": "test"},
        "training_stats": {"rows": 4},
        "predictions": pl.DataFrame(
            schema={"request_id": pl.String, "item_id": pl.String, "score": pl.Float64}
        ),
        "summary_records": [],
        "comparison": {},
        "per_request": pl.DataFrame(schema={"request_id": pl.String}),
    }
    artifact = tmp_path / "ranker"
    save_ranker_run(experiment, OmegaConf.create({"test": True}), artifact)
    loaded = load_ranker_run(artifact)
    assert loaded.feature_schema_version == PERSONAL_SCHEMA_VERSION
    assert loaded.tokenization_scheme is None
    shuffled = features.select(["item_id", *reversed(PERSONAL_FEATURE_COLUMNS), "request_id"])
    pred_a = predict_loaded_ranker(loaded, features)
    pred_b = predict_loaded_ranker(loaded, shuffled)
    assert pred_a.equals(pred_b)

    # Подмена порядка признаков в схеме и модели должна ловиться.
    swapped = tmp_path / "swapped"
    shutil.copytree(artifact, swapped)
    import hashlib

    schema_path = swapped / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["feature_names"] = list(reversed(PERSONAL_FEATURE_COLUMNS))
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    meta_path = swapped / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["artifact_sha256"]["feature_schema.json"] = hashlib.sha256(
        schema_path.read_bytes()
    ).hexdigest()
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="feature names mismatch"):
        load_ranker_run(swapped)


def test_personal_ranker_pipeline_set_ties_replay_and_no_judgments(tmp_path):
    slices = _two_train_slices(tmp_path)
    cfg = _pcfg(
        tmp_path,
        slices,
        run_id="p_rank",
        model={
            "loss_function": "QuerySoftMax",
            "iterations": 10,
            "depth": 2,
            "learning_rate": 0.1,
            "random_seed": 42,
            "task_type": "CPU",
            "thread_count": 2,
        },
    )
    info = run_personal(cfg, stage="all")
    root = info["output_dir"] / "2015-08-04_train"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert "hybrid_ranked" in summary["sources"]
    assert summary["ranker"]["training_stats"]["fit_groups"] > 0
    features = pl.read_parquet(root / "features.parquet")
    assert features.columns == ["request_id", "item_id", *PERSONAL_FEATURE_COLUMNS]
    assert features.null_count().to_numpy().sum() == 0
    ranked = pl.read_parquet(root / "ranked_candidates.parquet")
    assert ranked.columns == RANKED_CANDIDATE_COLUMNS
    hybrid = pl.read_parquet(root / "candidates.parquet").filter(
        pl.col("source") == "hybrid"
    )
    assert ranked.select(["request_id", "item_id"]).sort(
        ["request_id", "item_id"]
    ).equals(hybrid.select(["request_id", "item_id"]).sort(["request_id", "item_id"]))
    assert ranked.select(["request_id", "item_id"]).n_unique() == ranked.height
    comp = summary["comparisons"]["hybrid_ranked_vs_hybrid"]
    assert comp["recall_100"]["delta"] == 0
    assert comp["recall_100"]["wins"] == 0
    assert comp["recall_100"]["losses"] == 0
    assert comp["recall_100"]["ties"] > 0
    assert (
        summary["sources"]["hybrid_ranked"]["recall_100"]
        == summary["sources"]["hybrid"]["recall_100"]
    )
    # Повторный apply/evaluate не меняет артефакты и не переобучает модель.
    import hashlib

    before_ranked = hashlib.sha256((root / "ranked_candidates.parquet").read_bytes()).hexdigest()
    before_reports = {
        n: hashlib.sha256((root / n).read_bytes()).hexdigest()
        for n in ("metrics.json", "summary.json", "per_request.parquet")
    }
    model_file = root / "ranker" / "model.cbm"
    before_model = hashlib.sha256(model_file.read_bytes()).hexdigest()
    run_personal(cfg, stage="apply")
    assert hashlib.sha256((root / "ranked_candidates.parquet").read_bytes()).hexdigest() == before_ranked
    assert hashlib.sha256(model_file.read_bytes()).hexdigest() == before_model
    run_personal(cfg, stage="evaluate")
    assert {
        n: hashlib.sha256((root / n).read_bytes()).hexdigest()
        for n in ("metrics.json", "summary.json", "per_request.parquet")
    } == before_reports
    # features/apply не читают judgments входных срезов; evaluate требует их вернуть.
    backups = []
    for entry in slices:
        j = Path(entry["slice_dir"]) / "judgments.parquet"
        b = Path(entry["slice_dir"]) / "judgments.bak"
        j.rename(b)
        backups.append((j, b))
    try:
        run_personal(cfg, stage="apply")
        assert hashlib.sha256((root / "ranked_candidates.parquet").read_bytes()).hexdigest() == before_ranked
    finally:
        for j, b in backups:
            b.rename(j)
    run_personal(cfg, stage="evaluate")
    # Изменение схемы признаков/файлов ловится при apply.
    hp = root / "features.parquet"
    hp.write_bytes(hp.read_bytes() + b"x")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run_personal(cfg, stage="apply")


def test_personal_window_mismatch_and_feature_permutation(tmp_path):
    slice_dir = _slice(tmp_path)
    model = ALSModel(
        users=pl.DataFrame({"user_id": ["u1"], "uid": [0]}),
        items=pl.DataFrame({"item_id": ["iA"], "iid": [0]}),
        user_ids=("u1",),
        item_ids=("iA",),
        user_to_uid={"u1": 0},
        item_to_uid={"iA": 0},
        user_factors=np.zeros((1, 2), dtype=np.float32),
        item_factors=np.zeros((1, 2), dtype=np.float32),
        matrix=csr_matrix((1, 1), dtype=np.float32),
        metadata={"users": 1, "items": 1, "nnz": 0},
    )
    features, diag = build_personal_features(slice_dir, pl.DataFrame(), cutoff_ms=T)
    assert features.height == 0 and diag["judgments_not_read"] is True
    bad = _pcfg(
        tmp_path,
        [
            {
                "slice_dir": str(slice_dir),
                "split": "train",
                "cutoff_utc": "2015-08-10T00:00:00Z",
            }
        ],
        run_id="p_bad_window",
    )
    with pytest.raises(ValueError, match="cutoff"):
        run_personal(bad, stage="prepare")

    # Перестановка строк hybrid-кандидатов не меняет признаки.
    base = {
        "slice_dir": str(slice_dir),
        "split": "train",
        "cutoff_utc": "2015-08-03T00:00:00Z",
    }
    cfg = _pcfg(tmp_path, [base], run_id="p_perm")
    info = run_personal(cfg, stage="all")
    root = info["output_dir"] / "2015-08-03_train"
    candidates = pl.read_parquet(root / "candidates.parquet")
    original, _ = build_personal_features(slice_dir, candidates, cutoff_ms=T)
    shuffled, _ = build_personal_features(
        slice_dir,
        candidates.sample(fraction=1.0, shuffle=True, seed=13),
        cutoff_ms=T,
    )
    assert original.sort(["request_id", "item_id"]).equals(
        shuffled.sort(["request_id", "item_id"])
    )


def test_personal_apply_tie_break_equal_scores_and_shuffle(tmp_path, monkeypatch):
    from src.personal.features import apply_ranker_to_hybrid

    rows = []
    for rid in ("q1", "q2"):
        for rank, item in enumerate(("iB", "iA", "iC"), start=1):
            rows.append(
                {
                    "task": "personal",
                    "request_id": rid,
                    "source": "hybrid",
                    "protocol": "main",
                    "item_id": item,
                    "source_score": 1.0,
                    "source_rank": rank,
                    "final_rank": rank,
                    "origin": "recent",
                    "backfilled": False,
                    "origin_score": 1.0,
                    "origin_rank": rank,
                    "score_type": "last_ts",
                    "fallback_reason": "",
                    "filter_reason": "",
                    "als_dot": 0.0,
                }
            )
    hybrid = pl.DataFrame(rows).sort(["request_id", "final_rank"])
    feature_cols = [c for c in PERSONAL_FEATURE_COLUMNS]
    features = hybrid.select(
        ["request_id", "item_id"]
        + [
            pl.col("final_rank").cast(pl.Float64).alias(name)
            if name == "hybrid_rank"
            else pl.lit(0.0).alias(name)
            for name in feature_cols
        ]
    )
    pred = features.select(["request_id", "item_id"]).with_columns(
        pl.lit(0.0).alias("score")
    )

    class FakeLoaded:
        feature_schema_version = PERSONAL_SCHEMA_VERSION

    monkeypatch.setattr(
        "src.ranking.predict_loaded_ranker", lambda loaded, f: pred.sort(["request_id", "item_id"])
    )
    ranked, diag = apply_ranker_to_hybrid(FakeLoaded(), features, hybrid)
    assert not diag["candidate_set_changed"]
    # Все скоры равны: порядок по исходному hybrid rank, затем item_id.
    assert ranked.filter(pl.col("request_id") == "q1")["item_id"].to_list() == [
        "iB",
        "iA",
        "iC",
    ]
    assert ranked.filter(pl.col("request_id") == "q1")["final_rank"].to_list() == [
        1,
        2,
        3,
    ]
    shuffled = hybrid.sample(fraction=1.0, shuffle=True, seed=7)
    ranked2, _ = apply_ranker_to_hybrid(FakeLoaded(), features, shuffled)
    assert ranked.select(["request_id", "item_id", "final_rank"]).equals(
        ranked2.select(["request_id", "item_id", "final_rank"])
    )
