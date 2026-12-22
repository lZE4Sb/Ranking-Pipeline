"""Проверки judged_pool baseline для профиля WANDS."""

import json
from pathlib import Path

import polars as pl
import pytest

from main import load_config, prepare_dataset, run_baselines

QUERY_HEADER = "query_id\tquery\tquery_class"
PRODUCT_HEADER = (
    "product_id\tproduct_name\tproduct_class\tcategory hierarchy\t"
    "product_description\tproduct_features\trating_count\taverage_rating\treview_count"
)
LABEL_HEADER = "id\tquery_id\tproduct_id\tlabel"


def _write_fixture(root: Path, n_queries: int = 6):
    raw = root / "raw"
    raw.mkdir(parents=True)
    queries = [f"q{i}\tquery {i}\tClass{i}" for i in range(n_queries)]
    products = [
        f"p{i}\tProduct {i}\tClass\tCat / Sub\tdesc\tfeat\t1.0\t4.0\t1.0"
        for i in range(n_queries)
    ]
    labels = [f"a{i}\tq{i}\tp{i}\tExact" for i in range(n_queries)]
    (raw / "query.csv").write_text("\n".join([QUERY_HEADER, *queries]) + "\n", encoding="utf-8")
    (raw / "product.csv").write_text(
        "\n".join([PRODUCT_HEADER, *products]) + "\n", encoding="utf-8"
    )
    (raw / "label.csv").write_text("\n".join([LABEL_HEADER, *labels]) + "\n", encoding="utf-8")
    return raw


def _cfg(tmp_path: Path):
    cfg = load_config("configs/wands.yaml")
    cfg.data.raw_dir = str(tmp_path / "raw")
    cfg.data.processed_dir = str(tmp_path / "processed")
    cfg.data.source_mode = "local"
    return cfg


def test_wands_baselines_validation_only_and_outputs(tmp_path):
    _write_fixture(tmp_path)
    cfg = _cfg(tmp_path)
    prepared = prepare_dataset(cfg)
    out = tmp_path / "out"
    rows = run_baselines(cfg, prepared, output_dir=out)

    assert rows
    assert {row["split"] for row in rows} == {"validation"}
    assert {row["protocol"] for row in rows} == {"judged_pool"}
    assert {row["metric"] for row in rows} == {"ndcg"}
    assert {row["baseline"] for row in rows} == {"constant", "random"}
    for row in rows:
        assert row["n_scored"] == 1
        assert "per_request" in row
        assert row["k"] == 10 and row["min_label"] is None

    payload = json.loads((out / "validation_baselines_summary.json").read_text(encoding="utf-8"))
    assert set(payload) == {"metadata", "records"}
    metadata = payload["metadata"]
    assert metadata["debug"] is False
    assert metadata["split_seed"] == 42
    assert metadata["split_id"] == prepared.split_id
    assert metadata["adapter"] == "wands"
    summary = payload["records"]
    assert len(summary) == len(rows)
    assert all("per_request" not in rec for rec in summary)

    per_request = pl.read_parquet(out / "validation_baselines_per_request.parquet")
    assert set(per_request["split"].unique().to_list()) == {"validation"}
    assert {"request_id", "value", "status", "baseline", "metric"}.issubset(
        per_request.columns
    )


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data" / "wands" / "raw" / "label.csv").exists(),
    reason="Локальные исходники WANDS недоступны",
)
def test_integration_wands_baseline_ndcg_reference(tmp_path):
    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root / "reports" / "wands_reference.json").read_text(encoding="utf-8"))
    cfg = load_config("configs/wands.yaml")
    cfg.data.raw_dir = str(root / "data" / "wands" / "raw")
    cfg.data.processed_dir = str(tmp_path / "processed")
    cfg.data.source_mode = "pinned"

    prepared = prepare_dataset(cfg)
    rows = run_baselines(cfg, prepared, output_dir=tmp_path / "out")
    by_baseline = {row["baseline"]: row for row in rows}
    assert {row["split"] for row in rows} == {"validation"}
    normal = reference["normal"]["validation"]
    assert by_baseline["constant"]["value"] == pytest.approx(
        normal["constant_ndcg_at_10"], abs=1e-6
    )
    assert by_baseline["random"]["value"] == pytest.approx(
        normal["random_ndcg_at_10"], abs=1e-6
    )
    assert by_baseline["constant"]["n_scored"] == normal["n_scored"]

    cfg.general.debug = True
    debug_prepared = prepare_dataset(cfg)
    debug_rows = run_baselines(cfg, debug_prepared, output_dir=tmp_path / "out_debug")
    debug_by_baseline = {row["baseline"]: row for row in debug_rows}
    debug_ref = reference["debug"]["validation"]
    assert debug_by_baseline["constant"]["value"] == pytest.approx(
        debug_ref["constant_ndcg_at_10"], abs=1e-6
    )
    assert debug_by_baseline["random"]["value"] == pytest.approx(
        debug_ref["random_ndcg_at_10"], abs=1e-6
    )
    assert debug_by_baseline["constant"]["n_scored"] == debug_ref["n_scored"]
