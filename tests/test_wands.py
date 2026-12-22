"""Проверки адаптера WANDS: быстрые TSV-фикстуры и интеграция с эталоном."""

import hashlib
import json
from pathlib import Path

import polars as pl
import pytest

from src.data.wands import (
    WANDS_PINNED_SHA256,
    WANDS_REVISION,
    build_wands_dataset,
    judged_pool_pairs,
    load_wands_tables,
    read_wands_raw,
    save_wands_tables,
)

QUERY_HEADER = "query_id\tquery\tquery_class"
PRODUCT_HEADER = (
    "product_id\tproduct_name\tproduct_class\tcategory hierarchy\t"
    "product_description\tproduct_features\trating_count\taverage_rating\treview_count"
)
LABEL_HEADER = "id\tquery_id\tproduct_id\tlabel"


def _write_raw(tmp_path: Path, queries: list[str], products: list[str], labels: list[str]):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    (raw / "query.csv").write_text("\n".join([QUERY_HEADER, *queries]) + "\n", encoding="utf-8")
    (raw / "product.csv").write_text(
        "\n".join([PRODUCT_HEADER, *products]) + "\n", encoding="utf-8"
    )
    (raw / "label.csv").write_text("\n".join([LABEL_HEADER, *labels]) + "\n", encoding="utf-8")
    return raw


def _valid_fixture_rows():
    queries = ["q1\tred shoes\tShoes", "q2\tblue jacket\t"]
    products = [
        "001\tShoe One\tShoes\tCat / Sub\tdesc one\tfeat one\t15.0\t4.5\t15.0",
        "002\tShoe Two\tShoes\tCat / Sub\t\tfeat two\t\t\t",
        "003\tJacket\tJackets\tOuter\tjacket desc\tfeat three\t3.0\t4.0\t2.0",
    ]
    labels = [
        "a0\tq1\t001\tExact",
        "a1\tq1\t001\tExact",
        "b0\tq1\t002\tExact",
        "b1\tq1\t002\tPartial",
        "c0\tq2\t003\tIrrelevant",
    ]
    return queries, products, labels


def test_build_valid_fixture_and_conflict_rules(tmp_path):
    raw = _write_raw(tmp_path, *_valid_fixture_rows())
    ds = build_wands_dataset(raw, source_mode="local")

    # строковый ID "001" сохранён, дубль одинаковой метки свёрнут
    assert ds.requests["request_id"].to_list() == ["q1", "q2"]
    assert ds.catalog["item_id"].to_list() == ["001", "002", "003"]
    assert ds.judgments.select(["request_id", "item_id", "label"]).to_dicts() == [
        {"request_id": "q1", "item_id": "001", "label": 2},
        {"request_id": "q2", "item_id": "003", "label": 0},
    ]

    # конфликтная пара исключена целиком, все строки и id аннотаций сохранены
    assert ds.conflicts.height == 2
    assert set(ds.conflicts["id"].to_list()) == {"b0", "b1"}
    assert ds.conflicts.select(["query_id", "product_id"]).unique().to_dicts() == [
        {"query_id": "q1", "product_id": "002"}
    ]
    assert ds.judgments.filter(
        (pl.col("request_id") == "q1") & (pl.col("item_id") == "002")
    ).height == 0

    # пропуски необязательных атрибутов допустимы и не заполняются нулями
    row = ds.catalog.filter(pl.col("item_id") == "002").to_dicts()[0]
    assert row["product_description"] is None
    assert row["rating_count"] is None
    assert row["average_rating"] is None
    assert row["review_count"] is None
    assert row["category_hierarchy"] == "Cat / Sub"

    assert ds.labels == {"Irrelevant": 0, "Partial": 1, "Exact": 2}
    assert ds.candidates is None


def test_fixture_row_order_does_not_change_tables(tmp_path):
    queries, products, labels = _valid_fixture_rows()
    raw_a = _write_raw(tmp_path / "a", queries, products, labels)
    raw_b = _write_raw(
        tmp_path / "b", list(reversed(queries)), list(reversed(products)), list(reversed(labels))
    )
    a = build_wands_dataset(raw_a, source_mode="local")
    b = build_wands_dataset(raw_b, source_mode="local")
    assert a.requests.equals(b.requests)
    assert a.catalog.equals(b.catalog)
    assert a.judgments.equals(b.judgments)
    assert a.conflicts.equals(b.conflicts)


def test_parquet_roundtrip_and_pool_keys(tmp_path):
    raw = _write_raw(tmp_path, *_valid_fixture_rows())
    ds = build_wands_dataset(raw, source_mode="local")
    processed = tmp_path / "processed"
    save_wands_tables(ds, processed)
    loaded = load_wands_tables(processed)

    assert loaded.requests.equals(ds.requests)
    assert loaded.catalog.equals(ds.catalog)
    assert loaded.judgments.equals(ds.judgments)
    assert loaded.conflicts.equals(ds.conflicts)

    keys = judged_pool_pairs(loaded)
    assert keys.columns == ["request_id", "item_id"]
    assert keys.height == ds.judgments.height
    assert "label" not in keys.columns


def test_rejected_inputs_have_diagnostic_examples(tmp_path):
    queries, products, labels = _valid_fixture_rows()
    raw = _write_raw(tmp_path, queries, products, [*labels, "d0\tq1\t001\tGreat"])
    with pytest.raises(ValueError, match="пример"):
        build_wands_dataset(raw, source_mode="local")

    raw = _write_raw(tmp_path / "lost_q", queries, products, [*labels, "d0\tq999\t001\tExact"])
    with pytest.raises(ValueError, match="query_id"):
        build_wands_dataset(raw, source_mode="local")

    raw = _write_raw(tmp_path / "lost_p", queries, products, [*labels, "d0\tq1\t999\tExact"])
    with pytest.raises(ValueError, match="product_id"):
        build_wands_dataset(raw, source_mode="local")

    bad_products = list(products)
    bad_products[0] = "001\t   \tShoes\tCat / Sub\tdesc\tfeat\t1\t1\t1"
    raw = _write_raw(tmp_path / "empty_title", queries, bad_products, labels)
    with pytest.raises(ValueError, match="product_name"):
        build_wands_dataset(raw, source_mode="local")


def test_missing_raw_file_raises(tmp_path):
    raw = _write_raw(tmp_path, *_valid_fixture_rows())
    (raw / "label.csv").unlink()
    with pytest.raises(FileNotFoundError):
        read_wands_raw(raw)


def test_pinned_mode_rejects_foreign_fixture(tmp_path):
    raw = _write_raw(tmp_path, *_valid_fixture_rows())
    with pytest.raises(ValueError, match="pinned"):
        build_wands_dataset(raw, source_mode="pinned")
    with pytest.raises(ValueError, match="source_mode"):
        build_wands_dataset(raw, source_mode="unknown")


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data" / "wands" / "raw" / "label.csv").exists(),
    reason="Локальные исходники WANDS недоступны",
)
def test_integration_wands_reference_counts():
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "wands" / "raw"
    reference = json.loads((root / "reports" / "wands_reference.json").read_text(encoding="utf-8"))

    assert WANDS_PINNED_SHA256 == reference["raw_sha256"]
    assert WANDS_REVISION == reference["wands_commit"]
    for filename, expected_hash in reference["raw_sha256"].items():
        digest = hashlib.sha256((raw_dir / filename).read_bytes()).hexdigest()
        assert digest == expected_hash

    raw = read_wands_raw(raw_dir)
    assert raw["queries"].height == reference["dataset"]["requests"]
    assert raw["products"].height == reference["dataset"]["catalog"]
    assert raw["labels"].height == reference["dataset"]["raw_judgments"]

    ds = build_wands_dataset(raw_dir, source_mode="pinned")
    assert ds.requests.height == reference["dataset"]["requests"]
    assert ds.catalog.height == reference["dataset"]["catalog"]
    assert ds.judgments.height == reference["dataset"]["clean_pairs"]
    assert ds.conflicts.height == reference["dataset"]["conflict_rows"]
    assert ds.conflicts.select(["query_id", "product_id"]).unique().height == reference["dataset"]["conflict_pairs"]

    counts = {
        "Irrelevant": ds.judgments.filter(pl.col("label") == 0).height,
        "Partial": ds.judgments.filter(pl.col("label") == 1).height,
        "Exact": ds.judgments.filter(pl.col("label") == 2).height,
    }
    assert counts == reference["dataset"]["labels"]
