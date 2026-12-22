"""Проверки сквозного поиска WANDS: стадии, CLI, отчёты и контрольные числа."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from omegaconf import OmegaConf

from main import load_config, prepare_dataset
from src.ranking import save_ranker_run
from src.search import (
    rank_custom_candidates,
    rank_new_pairs,
    run_search,
    search_query,
)

QUERY_HEADER = "query_id\tquery\tquery_class"
PRODUCT_HEADER = (
    "product_id\tproduct_name\tproduct_class\tcategory hierarchy\t"
    "product_description\tproduct_features\trating_count\taverage_rating\treview_count"
)
LABEL_HEADER = "id\tquery_id\tproduct_id\tlabel"


def _write_tiny_wands(root: Path, n_queries: int = 8):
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


def _build_tiny_ranker(
    tmp_path: Path,
    raw: Path,
    processed: Path,
    *,
    debug: bool = False,
    ranker_root: Path | None = None,
):
    from main import run_ranker_experiment

    cfg_ranker = load_config("configs/wands_ranker.yaml")
    cfg_ranker.data.raw_dir = str(raw)
    cfg_ranker.data.processed_dir = str(processed)
    cfg_ranker.data.source_mode = "local"
    cfg_ranker.model.iterations = 2
    cfg_ranker.model.depth = 2
    cfg_ranker.model.thread_count = 1
    cfg_ranker.general.debug = debug
    prepared = prepare_dataset(cfg_ranker)
    experiment = run_ranker_experiment(cfg_ranker, prepared)
    root = ranker_root or (tmp_path / "ranker_root")
    artifact = root / ("debug" if debug else "full")
    save_ranker_run(experiment, cfg_ranker, artifact)
    return root


def _tiny_search_cfg(
    tmp_path: Path,
    raw: Path,
    processed: Path,
    ranker_root: Path,
    *,
    debug: bool = False,
):
    cfg = load_config("configs/wands_search.yaml")
    cfg.data.raw_dir = str(raw)
    cfg.data.processed_dir = str(processed)
    cfg.data.source_mode = "local"
    cfg.general.debug = debug
    cfg.search.ranker_root = str(ranker_root)
    return cfg


def test_search_config_validation(tmp_path):
    cfg = load_config("configs/wands_search.yaml")
    assert cfg.search.top_k == 10 and cfg.retrieval.k == 100

    def _load_bad(mutate):
        bad = OmegaConf.load("configs/wands_search.yaml")
        mutate(bad)
        path = tmp_path / "bad.yaml"
        OmegaConf.save(bad, path)
        return load_config(path)

    with pytest.raises(ValueError, match="combined"):
        _load_bad(lambda c: setattr(c, "model", OmegaConf.load("configs/wands_ranker.yaml").model))
    with pytest.raises(ValueError, match="top_k"):
        _load_bad(lambda c: setattr(c.search, "top_k", 101))
    with pytest.raises(ValueError, match="retrieval.b"):
        _load_bad(lambda c: setattr(c.retrieval, "b", 1.5))
    with pytest.raises(ValueError, match="retrieval.k"):
        _load_bad(lambda c: setattr(c.retrieval, "k", 0))
    with pytest.raises(ValueError, match="retrieval.k1"):
        _load_bad(lambda c: setattr(c.retrieval, "k1", float("nan")))


def test_search_pipeline_stages_cli_reports_and_custom_candidates(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    raw = _write_tiny_wands(tmp_path)
    processed = tmp_path / "processed"
    ranker_root = _build_tiny_ranker(tmp_path, raw, processed)
    cfg = _tiny_search_cfg(tmp_path, raw, processed, ranker_root)
    prepared = prepare_dataset(cfg)
    out = tmp_path / "outputs" / "wands" / "search" / "full"

    info = run_search(cfg, prepared, stage="all", output_dir=out)
    for name in (
        "requests.parquet",
        "catalog_texts.parquet",
        "candidates.parquet",
        "scores.parquet",
        "top10_bm25.parquet",
        "top10_ranked.parquet",
        "config.yaml",
        "metadata.json",
        "judged_pool/summary.json",
        "judged_pool/per_request.parquet",
        "full_catalog/summary.json",
        "full_catalog/per_request.parquet",
    ):
        assert (out / name).exists(), name

    metadata = __import__("json").loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["debug"] is False
    assert metadata["split_id"] == prepared.split_id
    assert metadata["ranker"]["artifact_split_id"] == prepared.split_id
    assert metadata["retrieval"]["k"] == 100
    assert "bm25s" in metadata["library_versions"]
    for key in ("build_index_sec", "retrieve_sec", "rank_sec"):
        assert key in metadata["timings"]
    assert "artifact_sha256" in metadata["ranker"]

    requests = pl.read_parquet(out / "requests.parquet")
    val_ids = set(
        prepared.request_splits.filter(pl.col("split") == "validation")[
            "request_id"
        ].to_list()
    )
    assert set(requests["request_id"].to_list()) == val_ids
    assert "test" not in set(
        prepared.request_splits.join(requests.select("request_id"), on="request_id", how="inner")["split"].to_list()
    )
    candidates = pl.read_parquet(out / "candidates.parquet")
    scores = pl.read_parquet(out / "scores.parquet")
    assert scores.height == candidates.height
    assert {"source_rank", "ranker_rank", "ranker_score"} <= set(scores.columns)
    assert pl.read_parquet(out / "top10_bm25.parquet").height <= 10 * len(val_ids)
    assert pl.read_parquet(out / "top10_ranked.parquet").height <= 10 * len(val_ids)

    full_summary = __import__("json").loads(
        (out / "full_catalog" / "summary.json").read_text(encoding="utf-8")
    )
    assert full_summary["recall_analysis"]["recall100_equal_before_after"] is True

    # Повторный rank в новом процессе без retrieve/fit и без разметки.
    cfg_path = tmp_path / "search_cfg.yaml"
    OmegaConf.save(cfg, cfg_path)
    scores_before = scores.sort(["request_id", "item_id"])
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    subprocess.run(
        [sys.executable, "-m", "main", "--config", str(cfg_path), "--stage", "rank"],
        check=True,
        cwd=tmp_path,
        env=env,
    )
    scores_after = pl.read_parquet(out / "scores.parquet").sort(["request_id", "item_id"])
    assert scores_after.select(
        ["request_id", "item_id", "source_score", "ranker_score", "source_rank", "ranker_rank"]
    ).equals(
        scores_before.select(
            ["request_id", "item_id", "source_score", "ranker_score", "source_rank", "ranker_rank"]
        )
    )

    # rank не вызывает построение индекса и обучение.
    def _fail(*args, **kwargs):
        raise AssertionError("stage rank must not build index or fit model")

    monkeypatch.setattr("src.search.build_index", _fail)
    monkeypatch.setattr("src.ranking.fit_catboost_ranker", _fail)
    rank_only = run_search(cfg, None, stage="rank", output_dir=out)
    assert rank_only["rank"]["scores"].height == candidates.height
    monkeypatch.undo()

    # Явно изменённая таблица кандидатов -> новый запуск с собственным run_id.
    modified = candidates.filter(pl.col("source_rank") <= 5)
    custom = rank_custom_candidates(
        cfg,
        modified,
        requests,
        prepared.dataset.catalog,
        run_id="custom-candidates-1",
        ranker_dir=ranker_root / "full",
        output_dir=tmp_path / "custom_run",
    )
    custom_meta = __import__("json").loads(
        (Path(custom["output_dir"]) / "metadata.json").read_text(encoding="utf-8")
    )
    assert custom_meta["run_id"] == "custom-candidates-1"
    assert custom_meta["custom_run"] is True
    assert custom["scores"].height == modified.height
    assert candidates.height > modified.height

    # Независимый вызов для новой фразы и внешней таблицы пар.
    new_result = search_query(cfg, "phrase 0", top_k=3)
    assert new_result.height <= 3
    assert set(new_result["request_id"].unique().to_list()) == {"__query__"}
    assert {"source_score", "ranker_score", "final_rank"} <= set(new_result.columns)
    empty_result = search_query(cfg, "!!!")
    assert empty_result.height == 0
    assert "ranker_score" in empty_result.columns

    sample_keys = prepared.judgments.filter(
        pl.col("split") == "validation"
    ).select(["request_id", "item_id"]).head(5)
    ranked_pairs = rank_new_pairs(cfg, sample_keys)
    assert ranked_pairs.height == sample_keys.height
    assert ranked_pairs["score"].is_finite().all()


def test_debug_search_does_not_overwrite_full(tmp_path):
    raw = _write_tiny_wands(tmp_path)
    processed = tmp_path / "processed"
    ranker_root = _build_tiny_ranker(tmp_path, raw, processed, debug=False)
    _build_tiny_ranker(tmp_path, raw, processed, debug=True, ranker_root=ranker_root)

    cfg_full = _tiny_search_cfg(tmp_path, raw, processed, ranker_root, debug=False)
    prep_full = prepare_dataset(cfg_full)
    full_out = tmp_path / "outputs" / "wands" / "search" / "full"
    run_search(cfg_full, prep_full, stage="all", output_dir=full_out)
    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in full_out.rglob("*")
        if p.is_file()
    }

    cfg_debug = _tiny_search_cfg(tmp_path, raw, processed, ranker_root, debug=True)
    prep_debug = prepare_dataset(cfg_debug)
    debug_out = tmp_path / "outputs" / "wands" / "search" / "debug"
    run_search(cfg_debug, prep_debug, stage="all", output_dir=debug_out)
    after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in full_out.rglob("*")
        if p.is_file()
    }
    assert before == after

    meta = __import__("json").loads((debug_out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["debug"] is True
    assert meta["split_id"] == prep_debug.split_id
    debug_requests = pl.read_parquet(debug_out / "requests.parquet")
    assert set(debug_requests["request_id"].to_list()) <= set(
        prep_full.request_splits.filter(pl.col("split") == "validation")[
            "request_id"
        ].to_list()
    )


def test_search_query_top_k_and_zero_pairs_guards(tmp_path):
    cfg = load_config("configs/wands_search.yaml")
    cfg.data.raw_dir = str(tmp_path / "missing_raw")
    cfg.data.processed_dir = str(tmp_path / "missing_processed")
    for bad in (0, -1, 1.5, "3", True):
        with pytest.raises(ValueError, match="top_k"):
            search_query(cfg, "phrase", top_k=bad)

    empty_keys = pl.DataFrame(
        schema={"request_id": pl.String, "item_id": pl.String}
    )
    result = rank_new_pairs(cfg, empty_keys)
    assert result.height == 0
    assert result.columns == ["request_id", "item_id", "score"]


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data" / "wands" / "raw" / "label.csv").exists(),
    reason="Локальные исходники WANDS недоступны",
)
def test_integration_wands_search_pilot_numbers(tmp_path):
    from main import run_ranker_experiment

    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "wands" / "raw"
    processed = tmp_path / "processed"
    ranker_root = tmp_path / "ranker_root"

    cfg_ranker = load_config("configs/wands_ranker.yaml")
    cfg_ranker.data.raw_dir = str(raw_dir)
    cfg_ranker.data.processed_dir = str(processed)
    cfg_ranker.data.source_mode = "pinned"
    prepared_ranker = prepare_dataset(cfg_ranker)
    experiment = run_ranker_experiment(cfg_ranker, prepared_ranker)
    save_ranker_run(experiment, cfg_ranker, ranker_root / "full")

    cfg = load_config("configs/wands_search.yaml")
    cfg.data.raw_dir = str(raw_dir)
    cfg.data.processed_dir = str(processed)
    cfg.data.source_mode = "pinned"
    cfg.search.ranker_root = str(ranker_root)
    prepared = prepare_dataset(cfg)
    out = tmp_path / "search_full"
    info = run_search(cfg, prepared, stage="all", output_dir=out)

    candidates = pl.read_parquet(out / "candidates.parquet")
    assert candidates.height == 9401
    assert candidates["request_id"].n_unique() == 96
    meta = __import__("json").loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["candidates_rows"] == 9401

    judged = {
        (row["method"], row["k"]): row
        for row in info["evaluate"]["judged_pool"]
        if row["metric"] == "ndcg"
    }
    assert judged[("bm25", 10)]["value"] == pytest.approx(0.713085, abs=1e-6)
    assert judged[("catboost", 10)]["value"] == pytest.approx(0.725372, abs=1e-6)

    full = {
        (row["method"], row["metric"], row["k"]): row
        for row in info["evaluate"]["full_catalog"]
    }
    assert full[("bm25", "recall", 100)]["value"] == pytest.approx(0.521105, abs=1e-6)
    assert full[("bm25_catboost", "recall", 100)]["value"] == pytest.approx(0.521105, abs=1e-6)
    assert full[("bm25", "recall", 10)]["value"] == pytest.approx(0.258851, abs=1e-6)
    assert full[("bm25_catboost", "recall", 10)]["value"] == pytest.approx(0.204881, abs=1e-6)
    assert full[("bm25", "mrr", 10)]["value"] == pytest.approx(0.572405, abs=1e-6)
    assert full[("bm25_catboost", "mrr", 10)]["value"] == pytest.approx(0.579386, abs=1e-6)
    assert full[("bm25", "judged", 10)]["value"] == pytest.approx(0.869792, abs=1e-6)
    assert full[("bm25_catboost", "judged", 10)]["value"] == pytest.approx(0.744792, abs=1e-6)

    recall = info["evaluate"]["recall_analysis"]
    assert recall["recall100_equal_before_after"] is True
    assert recall["zero_recall100_among_with_exact"] == 8
    assert recall["recall10_improved"] == 8
    assert recall["recall10_unchanged"] == 47
    assert recall["recall10_degraded"] == 21

    scores = pl.read_parquet(out / "scores.parquet")
    row_271 = scores.filter(
        (pl.col("request_id") == "271") & (pl.col("item_id") == "8969")
    ).to_dicts()[0]
    assert (row_271["source_rank"], row_271["ranker_rank"]) == (8, 15)
    row_94 = scores.filter(
        (pl.col("request_id") == "94") & (pl.col("item_id") == "22202")
    ).to_dicts()[0]
    assert (row_94["source_rank"], row_94["ranker_rank"]) == (11, 1)
    top_94 = pl.read_parquet(out / "top10_ranked.parquet").filter(
        pl.col("request_id") == "94"
    )
    exact_94 = {"10946", "22202", "23287", "23290"}
    assert len(exact_94 & set(top_94["item_id"].to_list())) == 1
    assert candidates.filter(pl.col("request_id") == "370").filter(
        pl.col("item_id") == "30305"
    ).height == 0
