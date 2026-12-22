"""Проверки раздельных отчётов judged_pool и full_catalog на validation."""

import json
from pathlib import Path

import polars as pl

from main import load_config, prepare_dataset, run_ranker_experiment
from src.ranking import save_ranker_run
from src.search import rank_custom_candidates, run_evaluate, run_search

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


def _setup(tmp_path: Path):
    raw = _write_fixture(tmp_path)
    processed = tmp_path / "processed"
    ranker_root = tmp_path / "ranker_root"

    cfg_ranker = load_config("configs/wands_ranker.yaml")
    cfg_ranker.data.raw_dir = str(raw)
    cfg_ranker.data.processed_dir = str(processed)
    cfg_ranker.data.source_mode = "local"
    cfg_ranker.model.iterations = 2
    cfg_ranker.model.depth = 2
    cfg_ranker.model.thread_count = 1
    prepared_ranker = prepare_dataset(cfg_ranker)
    experiment = run_ranker_experiment(cfg_ranker, prepared_ranker)
    save_ranker_run(experiment, cfg_ranker, ranker_root / "full")

    cfg = load_config("configs/wands_search.yaml")
    cfg.data.raw_dir = str(raw)
    cfg.data.processed_dir = str(processed)
    cfg.data.source_mode = "local"
    cfg.search.ranker_root = str(ranker_root)
    prepared = prepare_dataset(cfg)
    return cfg, prepared, ranker_root


def test_reports_separate_and_handle_empty_outputs(tmp_path):
    cfg, prepared, ranker_root = _setup(tmp_path)
    val_ids = sorted(
        prepared.request_splits.filter(pl.col("split") == "validation")[
            "request_id"
        ].to_list()
    )
    test_ids = set(
        prepared.request_splits.filter(pl.col("split") == "test")["request_id"].to_list()
    )
    assert len(val_ids) >= 2

    base_dir = tmp_path / "search_all"
    run_search(cfg, prepared, stage="all", output_dir=base_dir)

    for protocol in ("judged_pool", "full_catalog"):
        summary = json.loads(
            (base_dir / protocol / "summary.json").read_text(encoding="utf-8")
        )
        assert summary["protocol"] == protocol
        assert summary["split"] == "validation"
        assert summary["records"]
        per_request = pl.read_parquet(base_dir / protocol / "per_request.parquet")
        assert set(per_request["request_id"].to_list()) == set(val_ids)
        assert not (set(per_request["request_id"].to_list()) & test_ids)

    requests = pl.read_parquet(base_dir / "requests.parquet")
    assert set(requests["request_id"].to_list()) == set(val_ids)

    # Искусственно убираем всю выдачу одного запроса и Exact другого.
    candidates = pl.read_parquet(base_dir / "candidates.parquet")
    rid_empty, rid_no_exact = val_ids[0], val_ids[1]
    exact_other = set(
        prepared.judgments.filter(
            (pl.col("split") == "validation")
            & (pl.col("request_id") == rid_no_exact)
            & (pl.col("label") == 2)
        )["item_id"].to_list()
    )
    modified = (
        candidates.filter(
            ~(
                (pl.col("request_id") == rid_empty)
                | (
                    (pl.col("request_id") == rid_no_exact)
                    & pl.col("item_id").is_in(sorted(exact_other))
                )
            )
        )
        .sort(["request_id", "source_rank"])
        .with_columns(
            pl.col("item_id")
            .cum_count()
            .over("request_id")
            .cast(pl.Int64)
            .alias("source_rank")
        )
    )
    custom_dir = tmp_path / "search_custom"
    rank_custom_candidates(
        cfg,
        modified,
        requests,
        prepared.dataset.catalog,
        run_id="eval-custom",
        ranker_dir=ranker_root / "full",
        output_dir=custom_dir,
    )
    evaluation = run_evaluate(cfg, prepared, custom_dir)

    jp_summary = json.loads(
        (custom_dir / "judged_pool" / "summary.json").read_text(encoding="utf-8")
    )
    assert {row["metric"] for row in jp_summary["records"]} == {"ndcg"}
    assert {row["method"] for row in jp_summary["records"]} == {"bm25", "catboost"}

    fc_summary = json.loads(
        (custom_dir / "full_catalog" / "summary.json").read_text(encoding="utf-8")
    )
    assert evaluation["recall_analysis"]["recall100_equal_before_after"] is True
    for record in fc_summary["records"]:
        assert record["n_total"] == len(val_ids)
        if record["metric"] in ("recall", "mrr"):
            assert record["min_label"] == 2
        if record["metric"] == "judged":
            assert record["min_label"] is None

    per_request = pl.read_parquet(
        custom_dir / "full_catalog" / "per_request.parquet"
    )
    for method in ("bm25", "bm25_catboost"):
        for metric in ("recall", "mrr", "judged"):
            subset = per_request.filter(
                (pl.col("method") == method)
                & (pl.col("metric") == metric)
                & (pl.col("k") == 10)
            )
            assert set(subset["request_id"].to_list()) == set(val_ids)

    def row_for(request_id, method, metric):
        return per_request.filter(
            (pl.col("method") == method)
            & (pl.col("metric") == metric)
            & (pl.col("k") == 10)
            & (pl.col("request_id") == request_id)
        ).to_dicts()[0]

    # пустая выдача с известным Exact: Recall/MRR = 0, Judged исключён
    empty_recall = row_for(rid_empty, "bm25", "recall")
    assert empty_recall["status"] == "scored"
    assert empty_recall["value"] == 0.0
    empty_mrr = row_for(rid_empty, "bm25", "mrr")
    assert empty_mrr["status"] == "scored" and empty_mrr["value"] == 0.0
    empty_judged = row_for(rid_empty, "bm25", "judged")
    assert empty_judged["status"] == "empty_output"
    assert empty_judged["value"] is None

    # без найденных Exact, но с известными Exact в разметке: Recall = 0
    no_exact_recall = row_for(rid_no_exact, "bm25", "recall")
    assert no_exact_recall["status"] == "scored"
    assert no_exact_recall["value"] == 0.0
    assert not (
        set(per_request["request_id"].to_list()) & test_ids
    )
