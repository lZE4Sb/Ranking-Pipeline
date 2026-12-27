"""Расширенные метрики personal (этап 14): NDCG, Precision, MAP, coverage/novelty."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import polars as pl

REQUEST_ID = "request_id"
ITEM_ID = "item_id"
LABEL = "label"


def _gain(label: int) -> float:
    return float((2 ** int(label)) - 1)


def extended_metrics(
    request_ids: list[str],
    candidates: pl.DataFrame,
    judgments: pl.DataFrame,
    *,
    history: pl.DataFrame | None = None,
    requests: pl.DataFrame | None = None,
    catalog_size: int | None = None,
    ks: tuple[int, int] = (10, 100),
    precision_k: int = 10,
    map_k: int = 100,
) -> tuple[dict, pl.DataFrame]:
    """Посчитать NDCG@K (гейны 1/2/3), Precision@10, MAP@100 и novelty/coverage."""
    ids = sorted(set(str(x) for x in request_ids))
    id_set = set(ids)
    if candidates.height:
        cand = (
            candidates.filter(pl.col(REQUEST_ID).is_in(list(id_set)))
            .select(
                REQUEST_ID,
                ITEM_ID,
                pl.col("final_rank").cast(pl.Int64).alias("rank"),
            )
            .sort([REQUEST_ID, "rank"])
        )
    else:
        cand = pl.DataFrame(schema={
            REQUEST_ID: pl.String, ITEM_ID: pl.String, "rank": pl.Int64,
        })
    lists: dict[str, list[str]] = defaultdict(list)
    for rid, item in cand.select([REQUEST_ID, ITEM_ID]).iter_rows():
        lists[str(rid)].append(str(item))
    ratings: dict[str, dict[str, int]] = defaultdict(dict)
    if judgments.height:
        jf = judgments.filter(pl.col(REQUEST_ID).is_in(list(id_set)))
        for rid, item, label in jf.select([REQUEST_ID, ITEM_ID, LABEL]).iter_rows():
            if int(label) > 0:
                ratings[str(rid)][str(item)] = int(label)
    rows = []
    for rid in ids:
        items = lists.get(rid, [])
        rel = ratings.get(rid, {})
        scorable = bool(rel)
        ndcg_vals = {}
        for k in ks:
            if not scorable:
                ndcg_vals[k] = (None, "no_known_positives")
                continue
            dcg = 0.0
            for pos, item in enumerate(items[:k], start=1):
                rating = rel.get(item)
                if rating is not None:
                    dcg += _gain(rating) / math.log2(pos + 1)
            ideal = sorted(rel.values(), reverse=True)[:k]
            idcg = sum(_gain(r) / math.log2(pos + 1) for pos, r in enumerate(ideal, start=1))
            if idcg <= 0:
                ndcg_vals[k] = (None, "zero_idcg")
            else:
                ndcg_vals[k] = (dcg / idcg, "scored")
        if not scorable:
            p_val, p_status = None, "no_known_positives"
            map_val, map_status = None, "no_known_positives"
        else:
            p_hits = sum(1 for item in items[:precision_k] if item in rel)
            p_val, p_status = p_hits / float(precision_k), "scored"
            hits = 0
            ap = 0.0
            for pos, item in enumerate(items[:map_k], start=1):
                if item in rel:
                    hits += 1
                    ap += hits / pos
            denom = min(len(rel), map_k)
            map_val, map_status = (ap / denom if denom else None), "scored"
        row = {REQUEST_ID: rid}
        for k in ks:
            row[f"ndcg_{k}"], row[f"status_ndcg_{k}"] = ndcg_vals[k]
        row["precision_10"], row["status_precision_10"] = p_val, p_status
        row["map_100"], row["status_map_100"] = map_val, map_status
        rows.append(row)
    per_request = pl.DataFrame(rows) if rows else pl.DataFrame(schema={
        REQUEST_ID: pl.String, "ndcg_10": pl.Float64, "ndcg_100": pl.Float64,
        "precision_10": pl.Float64, "map_100": pl.Float64,
        "status_ndcg_10": pl.String, "status_ndcg_100": pl.String,
        "status_precision_10": pl.String, "status_map_100": pl.String,
    })
    metrics = {"n_requests": len(ids)}
    for name in (f"ndcg_{ks[0]}", f"ndcg_{ks[1]}", "precision_10", "map_100"):
        vals = [
            float(v) for v in per_request[name].to_list()
            if v is not None and math.isfinite(float(v))
        ] if per_request.height and name in per_request.columns else []
        metrics[name] = float(np.mean(vals)) if vals else None
        metrics[f"n_{name}"] = len(vals)
    # coverage
    unique_items = int(cand[ITEM_ID].n_unique()) if cand.height else 0
    metrics["coverage"] = (
        unique_items / catalog_size if catalog_size else None
    )
    metrics["unique_items_returned"] = unique_items
    # novelty: surprisal of returned items relative to view popularity in history
    if history is not None and history.height and candidates.height:
        views = (
            history.filter(pl.col("event_type") == "viewed")
            .group_by(ITEM_ID)
            .agg(pl.col("user_id").n_unique().cast(pl.Int64).alias("views"))
        )
        views_map = {
            str(i): int(v) for i, v in views.select([ITEM_ID, "views"]).iter_rows()
        }
        total_users = max(int(history["user_id"].n_unique()), 2)
        all_items = cand[ITEM_ID].to_list()
        surprisals = []
        for item in all_items:
            count = views_map.get(str(item), 0)
            p = count / total_users if count > 0 else 0.5 / (total_users + 1)
            surprisals.append(-math.log2(max(p, 1e-12)))
        metrics["novelty"] = float(np.mean(surprisals)) if surprisals else None
        # novelty share: share of returned items absent from user's H history
        if requests is not None and requests.height:
            user_by_rid = {
                str(r): str(u)
                for r, u in requests.select([REQUEST_ID, "user_id"]).iter_rows()
            }
            hist_pairs = set(
                (str(u), str(i))
                for u, i in history.select(["user_id", ITEM_ID]).unique().iter_rows()
            )
            rows_all = cand.select([REQUEST_ID, ITEM_ID]).iter_rows()
            total_ret = 0
            novel_ret = 0
            for rid, item in rows_all:
                uid = user_by_rid.get(str(rid))
                if uid is None:
                    continue
                total_ret += 1
                if (uid, str(item)) not in hist_pairs:
                    novel_ret += 1
            metrics["novel_item_share"] = novel_ret / total_ret if total_ret else None
        else:
            metrics["novel_item_share"] = None
    else:
        metrics["novelty"] = None
        metrics["novel_item_share"] = None
    return metrics, per_request


def paired_bootstrap_metric(
    left_values: np.ndarray,
    right_values: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Парный bootstrap right-left; 10000 повторов, seed 42."""
    delta = np.asarray(right_values, dtype=np.float64) - np.asarray(left_values, dtype=np.float64)
    n = delta.shape[0]
    if n == 0:
        return {"delta": None, "low": None, "high": None, "wins": 0,
                "ties": 0, "losses": 0, "n_pairs": 0,
                "procedure": "percentile_bootstrap_paired_10000_seed42"}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(int(n_boot), n))
    means = delta[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "delta": float(delta.mean()),
        "low": float(low),
        "high": float(high),
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
        "n_pairs": int(n),
        "procedure": f"percentile_bootstrap_paired_{int(n_boot)}_seed{seed}",
    }
