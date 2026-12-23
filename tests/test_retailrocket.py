"""Тесты RetailRocket 11a/11b: время, утечки, источники, метрики и sample."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pytest
from omegaconf import OmegaConf

from main import _validate_retailrocket, load_config
from src.retailrocket.evaluation import add_goal_diagnostics, evaluate_source
from src.retailrocket.io import DAY_MS, HOUR_MS, cutoff_ms, load_events_slice
from src.retailrocket.pipeline import run_retailrocket
from src.retailrocket.prepare import debug_selected_ids, prepare_windows
from src.retailrocket.sample import build_training_pairs
from src.retailrocket.sources import build_index, generate_chunk

T = cutoff_ms(datetime(2015, 8, 3, tzinfo=timezone.utc))
PIN = "3745aa83238b1e6d44d8fda209807899f420084398f94ddf745f3cbcfecbf9e7"


def _write_csv(path: Path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "visitorid", "event", "itemid", "transactionid"])
        for user, item, event, ts in events:
            writer.writerow([int(ts), user, event, item, ""])
    return path


def _cfg(tmp_path: Path, raw: Path, task: str = "personal", **overrides):
    r = {
        "task": task,
        "split": "train",
        "cutoff_utc": "2015-08-03T00:00:00Z",
        "output_root": str(tmp_path / "out"),
        "run_id": "rr_test_01",
        "source_run_id": None,
        "data": {
            "raw_path": str(raw),
            "source_mode": "local",
            "pinned_sha256": PIN,
            "local_identity": "synthetic_test",
        },
        "history_days": 28,
        "list_size": 100,
        "chunk_size": 2,
        "metrics": {"ks": [10, 100], "min_label": 1},
        "sample": {
            "enabled": True,
            "source": "recent_then_pop" if task == "personal" else "coview_then_pop",
            "random_negatives": 2,
            "rank_negatives": 2,
            "seed": 42,
        },
    }
    if task == "personal":
        r.update(
            {
                "active_days": 7,
                "target_days": 7,
                "sources": ["pop", "recent_then_pop", "novel_only_pop"],
            }
        )
    else:
        r.update(
            {
                "request_hours": 24,
                "target_hours": 24,
                "coview_max_previous": 20,
                "coview_window_ms": 1_800_000,
                "sources": ["pop", "coview_only", "coview_then_pop"],
            }
        )
    r.update(overrides)
    return OmegaConf.create({"general": {"seed": 42, "debug": False}, "retailrocket": r})


def _personal_events():
    start = T - 28 * DAY_MS
    end = T + 7 * DAY_MS
    return [
        ("u_early", "i_early", "view", start - HOUR_MS),
        ("u_late", "i_late", "view", end),
        ("u1", "iA", "view", T - 2 * DAY_MS),
        ("u1", "iB", "addtocart", T - 1 * DAY_MS),
        ("u1", "iA", "view", T - 2 * DAY_MS),  # duplicate
        ("u2", "iE", "view", T - 8 * DAY_MS),
        ("u2", "iF", "view", T - 5 * DAY_MS),
        ("u2", "iG", "view", T - 4 * DAY_MS),
        ("u2", "iH", "view", T - 3 * DAY_MS),
        ("u3", "iZ", "view", T - 7 * DAY_MS),  # active boundary inclusive
        ("u4", "iW", "view", T - 7 * DAY_MS - 1),  # inactive (outside 7d)
        ("u5", "iP", "view", T - 6 * DAY_MS),  # active, no targets
        ("u1", "iC", "view", T + HOUR_MS),
        ("u1", "iC", "addtocart", T + 2 * HOUR_MS),
        ("u1", "iA", "transaction", T + 3 * HOUR_MS),
        ("u2", "iX", "view", T + 6 * DAY_MS),
        ("u2", "iY", "addtocart", T + DAY_MS),
        ("u2", "iD", "view", end - 1),
        ("u3", "iZ", "view", T + DAY_MS),
        ("u4", "iIgnored", "view", T + HOUR_MS),
    ]


def _item_events():
    start = T - 28 * DAY_MS
    end = T + 48 * HOUR_MS
    return [
        ("u_early", "i_early", "view", start - HOUR_MS),
        ("u_late", "i_late", "view", end),
        ("u1", "iA", "view", T - 2 * DAY_MS),
        ("u1", "iB", "view", T - 2 * DAY_MS + 5 * 60_000),
        ("u1", "iC", "view", T - 1 * DAY_MS),
        ("u3", "iA", "view", T - 5 * DAY_MS),
        ("u3", "iB", "view", T - 5 * DAY_MS + 10 * 60_000),
        ("u3", "iZ", "view", T - 4 * DAY_MS),
        ("u4", "iF", "view", T - 4 * DAY_MS),
        ("u5", "iA", "view", T - 3 * DAY_MS),
        ("u5", "iB", "view", T - 3 * DAY_MS),  # simultaneous: no directed vote
        # future views: requests and targets
        ("u1", "iA", "view", T + HOUR_MS),
        ("u1", "iB", "view", T + HOUR_MS),
        ("u1", "iA", "view", T + HOUR_MS + 6 * 60_000),
        ("u1", "iC", "view", T + HOUR_MS + 12 * 60_000),
        ("u1", "iD", "view", T + HOUR_MS + 12 * 60_000),
        ("u1", "iE", "view", T + HOUR_MS + 13 * 60_000),
        ("u2", "iX", "view", T + 2 * HOUR_MS),
        ("u2", "iY", "view", T + 2 * HOUR_MS + 30 * 60_000),
        ("u2", "iBoundary", "view", T + 2 * HOUR_MS + 24 * HOUR_MS),
        ("u4", "iF", "view", T + 3 * HOUR_MS),
        ("u3", "iB", "view", T + 25 * HOUR_MS),
        ("u5", "iZ", "view", T + 4 * HOUR_MS),
        ("u6", "iB", "view", T + 5 * HOUR_MS),
    ]


def test_loader_validation_horizon_dedup_and_local_identity(tmp_path):
    rows = _personal_events()[:8]
    path = _write_csv(tmp_path / "events.csv", rows)
    events, meta = load_events_slice(
        path,
        start_ms=T - 28 * DAY_MS,
        end_ms=T + 7 * DAY_MS,
        source_mode="local",
        pinned_sha256=PIN,
        local_identity="id1",
    )
    assert meta["data_identity"]["local_identity"] == "id1"
    # early/late boundary sentinels excluded by slice [start, end)
    assert events.height == 5
    # missing horizon rejected
    short_rows = [r for r in rows if r[3] < T + 7 * DAY_MS]
    short = _write_csv(tmp_path / "short.csv", short_rows)
    with pytest.raises(ValueError, match="horizon"):
        load_events_slice(
            short,
            start_ms=T - 28 * DAY_MS,
            end_ms=T + 7 * DAY_MS,
            source_mode="local",
            pinned_sha256=PIN,
            local_identity="id1",
        )
    with pytest.raises(ValueError, match="local_identity"):
        load_events_slice(
            path,
            start_ms=T - 28 * DAY_MS,
            end_ms=T + 7 * DAY_MS,
            source_mode="local",
            pinned_sha256=PIN,
            local_identity=None,
        )
    # unknown event and null rejected
    bad = _write_csv(tmp_path / "bad.csv", rows + [("u", "i", "buy", T + 1)])
    with pytest.raises(ValueError, match="unknown event"):
        load_events_slice(
            bad,
            start_ms=T - 28 * DAY_MS,
            end_ms=T + 7 * DAY_MS,
            source_mode="local",
            pinned_sha256=PIN,
            local_identity="id1",
        )


def test_personal_prepare_boundaries_repeats_short_history_debug_and_leak(tmp_path):
    path = _write_csv(tmp_path / "events.csv", _personal_events())
    cfg = _cfg(tmp_path, path, "personal")
    _validate_retailrocket(cfg)
    out = prepare_windows(cfg, tmp_path / "root")
    requests = pl.read_parquet(tmp_path / "root" / "requests.parquet")
    judgments = pl.read_parquet(tmp_path / "root" / "judgments.parquet")
    history = pl.read_parquet(tmp_path / "root" / "history_events.parquet")
    catalog = pl.read_parquet(tmp_path / "root" / "catalog.parquet")
    assert set(requests["user_id"].to_list()) == {"u1", "u2", "u3", "u5"}
    assert judgments.filter(pl.col("request_id").str.contains(":u1")).select(
        ["item_id", "label", "is_novel"]
    ).sort("item_id").to_dicts() == [
        {"item_id": "iA", "label": 3, "is_novel": False},
        {"item_id": "iC", "label": 2, "is_novel": True},
    ]
    p = out["diagnostics"]["personal"]
    assert p["short_users_1_or_2_items"] == 3
    assert p["positive_pairs_by_label"] == {"1": 3, "2": 2, "3": 1}
    assert p["repeat_pairs"] == 2
    assert p["all_targets_repeat"] == 1
    assert p["users_with_targets"] == 3
    assert p["users_with_novel_targets"] == 2
    assert catalog.height == 9 and history.height == 9
    assert out["events_meta"]["dropped_duplicates"] == 1

    # row permutation + duplicate gives the same analytical content
    shuffled = list(reversed(_personal_events())) + [_personal_events()[2]]
    path2 = _write_csv(tmp_path / "events_shuffled.csv", shuffled)
    cfg2 = _cfg(tmp_path, path2, "personal")
    prepare_windows(cfg2, tmp_path / "root2")
    for name in ("requests.parquet", "judgments.parquet", "history_events.parquet", "catalog.parquet"):
        assert pl.read_parquet(tmp_path / "root" / name).equals(
            pl.read_parquet(tmp_path / "root2" / name)
        )

    # changing only future events (ts >= T) changes targets, not requests/history/catalog
    future_changed = _personal_events() + [("u2", "iExtra", "view", T + 2 * DAY_MS)]
    path3 = _write_csv(tmp_path / "events_future.csv", future_changed)
    cfg3 = _cfg(tmp_path, path3, "personal")
    prepare_windows(cfg3, tmp_path / "root3")
    for name in ("requests.parquet", "history_events.parquet", "catalog.parquet"):
        assert pl.read_parquet(tmp_path / "root" / name).equals(
            pl.read_parquet(tmp_path / "root3" / name)
        )
    j3 = pl.read_parquet(tmp_path / "root3" / "judgments.parquet")
    assert j3.height == judgments.height + 1

    # debug selects a deterministic subset and keeps history/catalog intact
    ids = sorted(requests["request_id"].to_list())
    selected = debug_selected_ids(42, ids)
    assert selected == debug_selected_ids(42, ids)
    cfg_debug = _cfg(tmp_path, path, "personal", run_id="rr_dbg")
    cfg_debug.general.debug = True
    prepare_windows(cfg_debug, tmp_path / "root_dbg")
    assert pl.read_parquet(tmp_path / "root_dbg" / "history_events.parquet").equals(history)
    assert pl.read_parquet(tmp_path / "root_dbg" / "catalog.parquet").equals(catalog)
    dbg_req = pl.read_parquet(tmp_path / "root_dbg" / "requests.parquet")
    assert set(dbg_req["request_id"].to_list()).issubset(set(ids))


def test_personal_pipeline_stages_cooldown_and_sample_stability(tmp_path):
    path = _write_csv(tmp_path / "events.csv", _personal_events())
    cfg = _cfg(tmp_path, path, "personal", chunk_size=1)
    root = tmp_path / "out" / "personal" / "full" / "rr_test_01"
    info = run_retailrocket(cfg, stage="prepare")
    assert info["output_dir"] == root
    # retrieve must work without judgments file (labels loaded only on evaluate)
    jpath = root / "judgments.parquet"
    backup = tmp_path / "judgments.bak"
    jpath.rename(backup)
    ret = run_retailrocket(cfg, stage="retrieve")
    assert ret["metadata"]["retrieval"]["candidate_rows"] > 0
    backup.rename(jpath)
    ev = run_retailrocket(cfg, stage="evaluate")
    # cold start: unknown user passed to retrieval falls back to popularity
    unknown_req = pl.DataFrame(
        {
            "request_id": [f"personal:{T}:unknown_user"],
            "task": ["personal"],
            "user_id": ["unknown_user"],
            "as_of": [T],
            "snapshot_ts": [T],
            "anchor_item_id": [None],
        },
        schema={
            "request_id": pl.String,
            "task": pl.String,
            "user_id": pl.String,
            "as_of": pl.Int64,
            "snapshot_ts": pl.Int64,
            "anchor_item_id": pl.String,
        },
    )
    idx_unknown = build_index(
        pl.read_parquet(root / "history_events.parquet"),
        unknown_req,
        {"task": "personal", "cutoff_ms": T, "list_size": 100},
    )
    cold = generate_chunk(
        unknown_req,
        idx_unknown,
        sources=["pop", "recent_then_pop", "novel_only_pop"],
        list_size=100,
    )
    pop_ids = cold.filter(pl.col("source") == "pop")["item_id"].to_list()
    assert pop_ids
    assert cold.filter(pl.col("source") == "recent_then_pop")["item_id"].to_list() == pop_ids
    assert cold.filter(pl.col("source") == "novel_only_pop")["item_id"].to_list() == pop_ids
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["test_used"] is False
    assert summary["previously_used"] is False
    assert summary["invariants"]["no_duplicates"] is True
    assert summary["invariants"]["candidate_budget_ok"] is True
    # target iC/iD outside catalog kept in denominator; sources exist
    assert set(summary["sources"]) == {"pop", "recent_then_pop", "novel_only_pop"}
    assert summary["sources"]["novel_only_pop"]["n_scored"] == 2  # u1 iC and u2 iX/iY/iD
    assert summary["sources"]["recent_then_pop"]["n_targets"] == 6
    # repeat evaluate: reports unchanged
    reports = ["metrics.json", "summary.json", "per_request.parquet"]
    before = {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in reports}
    run_retailrocket(cfg, stage="evaluate")
    assert {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in reports} == before
    # sample only train, stable under row permutation
    samp = run_retailrocket(cfg, stage="sample")
    pairs = pl.read_parquet(root / "training_pairs.parquet")
    stats = pl.read_parquet(root / "sample_stats.parquet")
    diag = json.loads((root / "sample_diagnostics.json").read_text(encoding="utf-8"))
    assert pairs.height > 0
    assert diag["n_without_target"] >= 1
    assert diag["n_with_target_but_no_found_positive"] >= 1
    assert pairs.filter(pl.col("pair_kind") == "positive").height == diag["n_positives_found_total"]
    assert pairs.filter(pl.col("pair_kind") == "weak_negative").filter(pl.col("label") != 0).height == 0
    requests = pl.read_parquet(root / "requests.parquet")
    judgments = pl.read_parquet(root / "judgments.parquet")
    candidates = pl.read_parquet(root / "candidates.parquet")
    pairs2, stats2, diag2 = build_training_pairs(
        requests.sample(fraction=1.0, shuffle=True, seed=7),
        judgments.sample(fraction=1.0, shuffle=True, seed=8),
        candidates.sample(fraction=1.0, shuffle=True, seed=9),
        task="personal",
        split="train",
        source="recent_then_pop",
        random_negatives=2,
        rank_negatives=2,
        seed=42,
        chunk_size=2,
    )
    assert pairs.sort(["request_id", "item_id", "pair_kind", "negative_method"]).equals(
        pairs2.sort(["request_id", "item_id", "pair_kind", "negative_method"])
    )
    assert stats.sort("request_id").equals(stats2.sort("request_id"))
    assert diag["n_positives_found_total"] == diag2["n_positives_found_total"]
    # chunk_size invariance on another run
    cfg_big = _cfg(tmp_path, path, "personal", run_id="rr_big", chunk_size=100)
    run_retailrocket(cfg_big, stage="all")
    big_root = tmp_path / "out" / "personal" / "full" / "rr_big"
    assert (
        pl.read_parquet(root / "candidates.parquet").sort(["request_id", "source", "final_rank"]).equals(
            pl.read_parquet(big_root / "candidates.parquet").sort(["request_id", "source", "final_rank"])
        )
    )
    a = json.loads((root / "summary.json").read_text())["sources"]
    b = json.loads((big_root / "summary.json").read_text())["sources"]
    assert {k: v["recall_10"] for k, v in a.items()} == {k: v["recall_10"] for k, v in b.items()}
    # validation split cannot sample
    cfg_val = _cfg(tmp_path, path, "personal", run_id="rr_val", split="validation")
    assert _validate_retailrocket(cfg_val) is None
    val_root = tmp_path / "out" / "personal" / "full" / "rr_val"
    run_retailrocket(cfg_val, stage="prepare")
    with pytest.raises(ValueError, match="train"):
        run_retailrocket(cfg_val, stage="sample")


def test_item_prepare_goals_anchor_exclusion_empty_catalog_and_future_leak(tmp_path):
    path = _write_csv(tmp_path / "events.csv", _item_events())
    cfg = _cfg(tmp_path, path, "item")
    _validate_retailrocket(cfg)
    out = prepare_windows(cfg, tmp_path / "root")
    requests = pl.read_parquet(tmp_path / "root" / "requests.parquet")
    judgments = pl.read_parquet(tmp_path / "root" / "judgments.parquet")
    history = pl.read_parquet(tmp_path / "root" / "history_events.parquet")
    catalog = pl.read_parquet(tmp_path / "root" / "catalog.parquet")
    assert requests.height == 6
    assert out["diagnostics"]["catalog"] == 5
    # simultaneous anchors create separate requests; repeated anchor skipped; simultaneous targets both
    u1_requests = requests.filter(pl.col("user_id") == "u1")
    assert set(u1_requests["anchor_item_id"].to_list()) == {"iA", "iB"}
    goals_by_anchor = {}
    for rid, anchor in u1_requests.select(["request_id", "anchor_item_id"]).iter_rows():
        goals_by_anchor[anchor] = sorted(
            judgments.filter(pl.col("request_id") == rid)["item_id"].to_list()
        )
    assert goals_by_anchor["iA"] == ["iC", "iD"]
    assert goals_by_anchor["iB"] == ["iA"]
    # u2 target boundary at t+24h excluded, unreachable target retained
    u2 = requests.filter(pl.col("user_id") == "u2")
    assert u2.height == 1 and u2["anchor_item_id"][0] == "iX"
    assert sorted(judgments.filter(pl.col("request_id") == u2["request_id"][0])["item_id"].to_list()) == ["iY"]
    # request at first view > T+24h not created
    assert requests.filter(pl.col("user_id") == "u3").height == 0
    stats = out["diagnostics"]["item"]
    assert stats["no_history_at_snapshot"] == 2
    assert stats["unseen_anchors"] == 1
    assert stats["multi_target"] == 1
    assert stats["positive_pairs"] == 4

    # retrieval uses only H+requests, excludes anchor on every path
    params = {
        "task": "item",
        "cutoff_ms": T,
        "coview_max_previous": 20,
        "coview_window_ms": 1_800_000,
        "list_size": 100,
    }
    index = build_index(history, requests, params)
    assert index["retrieval_diagnostics"]["no_neighbors"] == 5
    cands = generate_chunk(requests, index, sources=["pop", "coview_only", "coview_then_pop"], list_size=100)
    assert cands.select(["request_id", "source", "item_id"]).n_unique() == cands.height
    joined = cands.select(["request_id", "item_id"]).join(
        requests.select(["request_id", "anchor_item_id"]), on="request_id"
    )
    assert joined.filter(pl.col("item_id") == pl.col("anchor_item_id")).height == 0
    rid_a = requests.filter(pl.col("anchor_item_id") == "iA")["request_id"][0]
    cov = cands.filter((pl.col("request_id") == rid_a) & (pl.col("source") == "coview_only"))
    assert cov["item_id"].to_list() == ["iB"]  # only directed A->B neighbor
    pop_a = cands.filter((pl.col("request_id") == rid_a) & (pl.col("source") == "pop"))
    assert "iA" not in pop_a["item_id"].to_list()
    ct_a = cands.filter((pl.col("request_id") == rid_a) & (pl.col("source") == "coview_then_pop"))
    assert ct_a["item_id"].to_list()[0] == "iB"
    assert {r["origin"] for r in ct_a.to_dicts()[1:]} == {"pop_backfill"}
    assert all(r["backfilled"] for r in ct_a.to_dicts()[1:])
    # unknown anchor / no neighbors still have pop fallback and exclude anchor ID
    rid_x = requests.filter(pl.col("user_id") == "u2")["request_id"][0]
    ct_x = cands.filter((pl.col("request_id") == rid_x) & (pl.col("source") == "coview_then_pop"))
    assert ct_x.height == 5 and "iX" not in ct_x["item_id"].to_list()
    cov_x = cands.filter((pl.col("request_id") == rid_x) & (pl.col("source") == "coview_only"))
    assert cov_x.height == 0

    # changing only future after fixed anchors/t changes targets, not requests/H/catalog/candidates
    changed = _item_events() + [
        ("u4", "iG", "view", T + 4 * HOUR_MS),
    ]
    path2 = _write_csv(tmp_path / "events_future.csv", changed)
    cfg2 = _cfg(tmp_path, path2, "item")
    prepare_windows(cfg2, tmp_path / "root2")
    for name in ("requests.parquet", "history_events.parquet", "catalog.parquet"):
        assert pl.read_parquet(tmp_path / "root" / name).equals(
            pl.read_parquet(tmp_path / "root2" / name)
        )
    j2 = pl.read_parquet(tmp_path / "root2" / "judgments.parquet")
    assert j2.height == judgments.height + 1
    # fixed requests against the same H produce identical candidates
    index2 = build_index(history, requests, params)
    cands2 = generate_chunk(requests, index2, sources=["pop", "coview_only", "coview_then_pop"], list_size=100)
    assert cands.equals(cands2)

    # empty catalog: request exists, all sources return empty without error
    start = T - 28 * DAY_MS
    end = T + 48 * HOUR_MS
    empty_rows = [
        ("u_early", "i_early", "view", start - HOUR_MS),
        ("u_late", "i_late", "view", end),
        ("u1", "iAnchor", "view", T + HOUR_MS),
    ]
    path_empty = _write_csv(tmp_path / "empty_catalog.csv", empty_rows)
    cfg_empty = _cfg(tmp_path, path_empty, "item", run_id="rr_empty")
    out_empty = prepare_windows(cfg_empty, tmp_path / "root_empty")
    assert out_empty["diagnostics"]["catalog"] == 0
    r_empty = pl.read_parquet(tmp_path / "root_empty" / "requests.parquet")
    h_empty = pl.read_parquet(tmp_path / "root_empty" / "history_events.parquet")
    assert r_empty.height == 1 and h_empty.height == 0
    idx_empty = build_index(h_empty, r_empty, params)
    empty_c = generate_chunk(
        r_empty, idx_empty, sources=["pop", "coview_only", "coview_then_pop"], list_size=100
    )
    assert empty_c.height == 0


def test_item_pipeline_anchor_exclusion_metrics_and_config_validation(tmp_path):
    path = _write_csv(tmp_path / "events.csv", _item_events())
    cfg = _cfg(tmp_path, path, "item", chunk_size=2)
    root = tmp_path / "out" / "item" / "full" / "rr_test_01"
    run_retailrocket(cfg, stage="all")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["test_used"] is False
    assert summary["invariants"]["anchor_excluded"] is True
    assert summary["item"]["no_neighbors"] == 5
    # unreachable targets counted separately in metrics
    pop = summary["sources"]["pop"]
    assert pop["n_unreachable"] == 2
    assert pop["n_scored"] == 3
    assert pop["n_targets"] == 4
    # tampered candidates rejected on copy
    bad = tmp_path / "badroot"
    shutil.copytree(root, bad)
    c = pl.read_parquet(bad / "candidates.parquet")
    c.head(1).with_columns(pl.lit("changed").alias("item_id")).write_parquet(bad / "candidates.parquet")
    with pytest.raises(ValueError, match="candidates.parquet checksum mismatch"):
        run_retailrocket(cfg, stage="evaluate", output_dir=bad)
    # config validation
    cfg_bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg_bad.retailrocket.cutoff_utc = "2015-09-07T00:00:00Z"
    with pytest.raises(ValueError, match="test"):
        _validate_retailrocket(cfg_bad)
    cfg_bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg_bad.retailrocket.sources = ["pop", "recent_then_pop"]
    with pytest.raises(ValueError, match="unsupported"):
        _validate_retailrocket(cfg_bad)
    cfg_bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg_bad.retailrocket.metrics.min_label = 2
    with pytest.raises(ValueError, match="min_label"):
        _validate_retailrocket(cfg_bad)
    cfg_bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg_bad.retailrocket.data.source_mode = "local"
    cfg_bad.retailrocket.data.local_identity = None
    with pytest.raises(ValueError, match="local_identity"):
        _validate_retailrocket(cfg_bad)
    # old profiles still load without retailrocket sections
    assert load_config("configs/wands_policies.yaml").policies.run_id


@pytest.mark.parametrize("task,day,split,overrides,error", [
    ("personal", 24, "train", {}, "validation"),
    ("personal", 17, "train", {"target_days": 8}, "validation"),
    ("personal", 24, "validation", {"target_days": 15}, "test"),
    ("item", 24, "validation", {"target_hours": 320}, "test"),
    ("item", 17, "train", {"request_hours": 147}, "validation"),
    ("item", 10, "validation", {}, "validation"),
    ("personal", 4, "train", {}, "train"),
    ("personal", 3, "train", {"list_size": 101}, "list_size"),
])
def test_window_fails_before_io(task, day, split, overrides, error):
    cfg = load_config(f"configs/retailrocket_{task}.yaml")
    cfg.retailrocket.update(overrides)
    cfg.retailrocket.cutoff_utc = f"2015-08-{day:02d}T00:00:00Z"
    cfg.retailrocket.split = split
    with pytest.raises(ValueError, match=error):
        _validate_retailrocket(cfg)


def test_horizon_end_is_exclusive(tmp_path):
    cfg = load_config("configs/retailrocket_personal.yaml")
    cfg.retailrocket.update(dict(split="validation", cutoff_utc="2015-08-24T00:00:00Z", target_days=14))
    _validate_retailrocket(cfg)
    from src.retailrocket.io import TEST_CUTOFF_UTC
    with pytest.raises(ValueError, match="test"):
        load_events_slice(tmp_path / "absent.csv", start_ms=T,
                          end_ms=cutoff_ms(TEST_CUTOFF_UTC)+1, source_mode="local",
                          pinned_sha256=None, local_identity="synthetic")


def test_item_novelty_uses_frozen_history(tmp_path):
    path = _write_csv(tmp_path / "events.csv", _item_events())
    root = tmp_path / "data"
    prepare_windows(_cfg(tmp_path, path, "item"), root)
    goals = pl.read_parquet(root / "judgments.parquet")
    assert goals.filter(pl.col("item_id") == "iC")["is_novel"].to_list() == [False]
    assert goals.filter(pl.col("item_id") == "iD")["is_novel"].to_list() == [True]


@pytest.mark.parametrize("task", ["personal", "item"])
def test_debug_diagnostics_match_selected_cohort(tmp_path, task):
    events = _personal_events() if task == "personal" else _item_events()
    cfg = _cfg(tmp_path, _write_csv(tmp_path / "events.csv", events), task)
    cfg.general.debug = True
    meta = prepare_windows(cfg, tmp_path / "debug")
    d = meta["diagnostics"][task]
    n = meta["counts"]["requests"]
    assert n < meta["counts"]["full_requests_before_debug"]
    if task == "personal":
        assert d["active_users"] == d["short_users_1_or_2_items"] + d["users_3plus_items"] == n
        assert d["repeat_pairs"] + d["novel_pairs"] == meta["counts"]["judgments"]
    else:
        assert d["requests"] == n
        assert d["positive_pairs"] == meta["counts"]["judgments"]
        assert d["no_history_at_snapshot"] <= n


def test_replay_checks_metadata_before_sampling(tmp_path):
    path = _write_csv(tmp_path / "events.csv", _personal_events())
    cfg = _cfg(tmp_path, path, split="validation")
    root = run_retailrocket(cfg, stage="all")["output_dir"]
    p = root / "metadata.json"
    meta = json.loads(p.read_bytes())
    meta["split"] = "train"
    p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="split"):
        run_retailrocket(cfg, stage="sample")
    assert not (root / "training_pairs.parquet").exists()


def test_sampling_contract_and_separate_variants(tmp_path):
    cfg = _cfg(tmp_path, _write_csv(tmp_path / "events.csv", _personal_events()))
    cfg.retailrocket.sample.seed = None
    cfg.retailrocket.sample.random_negatives = 100
    root = run_retailrocket(cfg, stage="all")["output_dir"]
    from src.retailrocket.sample import select_training_variant
    pairs = pl.read_parquet(root / "training_pairs.parquet")
    stats = pl.read_parquet(root / "sample_stats.parquet")
    assert stats.filter(pl.col("n_negatives_available") !=
                        pl.col("n_candidates") - pl.col("n_positives_found")).is_empty()
    assert pairs.height > pairs.select("request_id", "item_id").n_unique()
    for method in ("first_by_rank", "random_without_replacement"):
        rows = select_training_variant(pairs, method)
        assert rows.height == rows.select("request_id", "item_id").n_unique()
        assert rows.filter(pl.col("label") > 0).height == stats["n_positives_found"].sum()
        assert set(rows["negative_method"].unique()) == {"none", method}
    with pytest.raises(ValueError, match="train"):
        build_training_pairs(pl.DataFrame(), pl.DataFrame(), pl.DataFrame(), task="personal",
                             split="validation", source="recent_then_pop",
                             random_negatives=1, rank_negatives=1, seed=42, chunk_size=3)
