"""Приёмочные тесты исправлений 06. Положить в tests/ и запускать из корня проекта.

Все записи и имитации повреждения файлов находятся в tmp_path. Нужен профиль search.
Целевой контракт новой версии описан в Ranking-06-review-and-07-task.md.
"""
from pathlib import Path
import shutil
import json

import polars as pl
import pytest

from main import load_config, prepare_dataset, run_ranker_experiment
from src import search
from src.ranking import save_ranker_run
from src.search import (
    rank_custom_candidates, run_evaluate, run_rank, run_retrieve, run_search, search_query,
)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    base = tmp_path_factory.mktemp("wands06")
    raw = base / "raw"
    raw.mkdir()
    q = ["query_id\tquery\tquery_class"]
    c = ["product_id\tproduct_name\tproduct_class\tcategory hierarchy\t"
         "product_description\tproduct_features\trating_count\taverage_rating\treview_count"]
    y = ["id\tquery_id\tproduct_id\tlabel"]

    def add(pid, title):
        c.append(f"{pid}\t{title}\tClass\tCat / Sub\tdesc\tfeat\t1.0\t4.0\t1.0")

    for i in range(8):
        q.append(f"q{i}\tphrase {i}\tClass")
        add(f"p{i}a",f"phrase {i} one")
        add(f"p{i}b",f"other title {i}")
        y.extend([f"a{i}\tq{i}\tp{i}a\tExact",f"b{i}\tq{i}\tp{i}b\tPartial"])
    for i in range(110):
        add(f"z{i:03}", "phrase")
    for filename, rows in (("query.csv",q),("product.csv",c),("label.csv",y)):
        (raw/filename).write_text("\n".join(rows)+"\n",encoding="utf-8")

    def profile(name):
        cfg = load_config(f"configs/wands_{name}.yaml")
        cfg.data.raw_dir = str(raw)
        cfg.data.processed_dir = str(base/"processed")
        cfg.data.source_mode = "local"
        return cfg

    train = profile("ranker")
    train.model.iterations = 2
    train.model.depth = 2
    train.model.thread_count = 1
    save_ranker_run(run_ranker_experiment(train,prepare_dataset(train)), train, base/"model"/"full")
    cfg = profile("search")
    cfg.search.ranker_root = str(base/"model")
    prepared = prepare_dataset(cfg)
    run_search(cfg, prepared, output_dir=base/"reference")
    return cfg, prepared, base/"reference"


@pytest.fixture
def case(demo,tmp_path):
    from copy import deepcopy
    cfg, prepared, original = demo
    target = tmp_path/"job"
    shutil.copytree(original, target)
    return deepcopy(cfg),prepared,target


def test_retrieve_preserves_existing_custom_run(case):
    cfg,p,out = case
    marker = out/"runs"/"manual"/"keep.txt"
    marker.parent.mkdir(parents=True,exist_ok=True)
    marker.write_text("manual", encoding="utf-8")
    try:
        run_retrieve(cfg,p,out)
    except FileExistsError:
        pass  # Допустимо явно отказать в перезаписи.
    assert marker.exists() and marker.read_text(encoding="utf-8")=="manual"


def test_failed_rank_preserves_last_successful_evaluation(case):
    cfg,_,out = case
    report = out/"full_catalog"/"summary.json"
    previous = report.read_bytes()
    with pytest.raises((ValueError,FileNotFoundError)):
        run_rank(cfg,out,ranker_dir=out/"missing")
    assert report.is_file() and report.read_bytes()==previous


@pytest.mark.parametrize("filename,col",[
    ("requests","query_text"),("catalog_texts","title"),("candidates","source_score")
])
def test_rank_refuses_untracked_inputs(case,filename,col):
    cfg,_,out = case
    file = out/f"{filename}.parquet"
    frame = pl.read_parquet(file)
    expr = pl.col(col)*2 if col=="source_score" else pl.lit("changed")
    frame.with_columns(expr.alias(col)).write_parquet(file)
    with pytest.raises(ValueError):
        run_rank(cfg,out)


def test_evaluate_refuses_untracked_scores(case):
    cfg,p,out = case
    file = out/"scores.parquet"
    pl.read_parquet(file).with_columns((pl.col("ranker_score")+1).alias("ranker_score")).write_parquet(file)
    with pytest.raises(ValueError):
        run_evaluate(cfg,p,out)


def test_evaluate_refuses_different_index_parameters(case):
    cfg,p,out = case
    cfg.retrieval.b=0.0
    with pytest.raises(ValueError):
        run_evaluate(cfg,p,out)


def test_cold_query_needs_only_catalog(case,tmp_path):
    cfg,_,_ = case
    products = tmp_path/"catalog_only"
    products.mkdir()
    shutil.copyfile(Path(cfg.data.raw_dir)/"product.csv",products/"product.csv")
    cfg.data.raw_dir = str(products)
    cfg.data.processed_dir = str(tmp_path/"no_cache")
    assert search_query(cfg,"phrase 2",top_k=3).height==3


def test_recall_invariance_is_checked_at_candidate_budget(case,tmp_path):
    cfg,p,out = case
    cfg.retrieval.k=200
    cfg.metrics.ks=[10,100,200]
    req=pl.read_parquet(out/"requests.parquet")
    # Управляемый набор после ручной правки. Exact идёт последним у источника.
    rows=[]
    for rid in req["request_id"]:
        items=[f"z{i:03}" for i in range(110)]+["p"+rid[1:]+"a"]
        rows.extend((rid,it,"bm25",float(200-j),j+1) for j,it in enumerate(items))
    pairs=pl.DataFrame(rows,schema=["request_id","item_id","source","source_score","source_rank"],orient="row")
    folder=tmp_path/"manual"
    rank_custom_candidates(cfg,pairs,req,p.dataset.catalog,run_id="controlled",output_dir=folder)
    scores=pl.read_parquet(folder/"scores.parquet")
    assert scores.filter(pl.col("item_id").str.starts_with("p"))["ranker_rank"].max()<=100
    records=run_evaluate(cfg,p,folder)["full_catalog"]
    def recalls(k):
        return {r["method"]:r["value"] for r in records if r["k"]==k and r["metric"]=="recall"}
    assert recalls(100)=={"bm25":0.0,"bm25_catboost":1.0}
    assert recalls(200)=={"bm25":1.0,"bm25_catboost":1.0}


def _snapshot(folder):
    return {f.relative_to(folder): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


@pytest.mark.parametrize("stage", ["rank", "evaluate"])
def test_failed_all_preserves_last_run(case, monkeypatch, stage):
    cfg, prepared, out = case
    before = _snapshot(out)

    def fail(*args, **kwargs):
        raise RuntimeError("controlled failure")

    monkeypatch.setattr(search, "run_" + stage, fail)
    with pytest.raises(RuntimeError, match="controlled failure"):
        search.run_search(cfg, prepared, stage="all", output_dir=out)
    assert _snapshot(out) == before


def test_reports_keep_unmanaged_files(case):
    cfg, prepared, out = case
    note = out / "full_catalog" / "manual-notes.txt"
    note.write_text("manual", encoding="utf-8")
    search.run_evaluate(cfg, prepared, out)
    assert note.is_file() and note.read_text(encoding="utf-8") == "manual"


def test_retrieve_does_not_replace_unmanaged_data(case, tmp_path):
    cfg, prepared, _ = case
    target = tmp_path / "other"
    target.mkdir()
    original = target / "candidates.parquet"
    original.write_bytes(b"belongs to another project")
    with pytest.raises(FileExistsError):
        search.run_retrieve(cfg, prepared, target)
    assert original.read_bytes() == b"belongs to another project"


def test_evaluate_requires_the_published_top_k(case):
    cfg, prepared, out = case
    cfg.search.top_k = 5
    before = _snapshot(out)
    with pytest.raises(ValueError):
        search.run_evaluate(cfg, prepared, out)
    assert _snapshot(out) == before
    search.run_rank(cfg, out)
    search.run_evaluate(cfg, prepared, out)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["top_files"]["final_k"] == 5
    assert (out / "top5_ranked.parquet").is_file()
    assert not (out / "top10_ranked.parquet").exists()


def test_rank_pairs_loads_only_missing_table(case, tmp_path):
    cfg, _, _ = case
    raw = Path(cfg.data.raw_dir)
    only = tmp_path / "only"
    only.mkdir()
    (only / "product.csv").write_bytes((raw / "product.csv").read_bytes())
    cfg.data.raw_dir = str(only)
    cfg.data.processed_dir = str(tmp_path / "empty")
    keys = pl.DataFrame({"request_id": ["new"], "item_id": ["p0a"]})
    requests = pl.DataFrame({"request_id": ["new"], "query_text": ["phrase 0"]})
    result = search.rank_new_pairs(cfg, keys, requests=requests)
    assert result.select(keys.columns).equals(keys)


def test_publication_error_rolls_back_every_file(case, monkeypatch):
    cfg, prepared, out = case
    cfg.search.top_k = 5
    before = _snapshot(out)
    real_replace = search.os.replace
    failed = False

    def fail_once(src, dst):
        nonlocal failed
        if not failed and Path(dst) == out / "metadata.json":
            failed = True
            raise PermissionError("controlled publication error")
        return real_replace(src, dst)

    monkeypatch.setattr(search.os, "replace", fail_once)
    with pytest.raises(PermissionError, match="controlled publication error"):
        search.run_search(cfg, prepared, stage="all", output_dir=out)
    assert failed
    assert _snapshot(out) == before
