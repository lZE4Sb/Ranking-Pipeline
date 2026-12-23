"""OOF-оценка benchmark A, фолды и парный bootstrap."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.data.contracts import ITEM_ID, REQUEST_ID
from src.metrics import evaluate_protocol

KEYS = [REQUEST_ID, ITEM_ID]
PRED_COLUMNS = [REQUEST_ID, ITEM_ID, "score"]


def _validate_predictions(
    preds: pl.DataFrame,
    expected_keys: pl.DataFrame,
    name: str,
) -> pl.DataFrame:
    missing = [c for c in PRED_COLUMNS if c not in preds.columns]
    if missing:
        raise ValueError(f"{name}: missing prediction columns {missing}")
    if preds.select(KEYS).null_count().to_numpy().sum() > 0:
        raise ValueError(f"{name}: prediction keys contain nulls")
    if preds[KEYS].n_unique() != preds.height:
        raise ValueError(f"{name}: duplicate prediction key pairs")
    scores = preds["score"].cast(pl.Float64).to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError(f"{name}: non-finite prediction scores")
    actual = preds.select(KEYS).sort(KEYS)
    expected = expected_keys.select(KEYS).sort(KEYS)
    if actual.height != expected.height or not actual.equals(expected):
        raise ValueError(f"{name}: prediction key set differs from expected pairs")
    return preds.select(PRED_COLUMNS).sort(KEYS)


def evaluate_predictions(
    ids: list[str],
    judgments: pl.DataFrame,
    predictions: dict[str, dict[str, pl.DataFrame]],
    cfg_metrics,
    *,
    scope: str,
    fold: int | None = None,
) -> tuple[list[dict], list[pl.DataFrame]]:
    records: list[dict] = []
    frames: list[pl.DataFrame] = []
    ks = [int(k) for k in cfg_metrics.ks]
    min_label = int(cfg_metrics.min_label)
    for protocol in ("judged_pool", "full_catalog"):
        metric_names = list(cfg_metrics.protocols.get(protocol, []))
        if not metric_names:
            raise ValueError(f"metrics.protocols.{protocol} must not be empty")
        for k in ks:
            for method, preds in predictions[protocol].items():
                result = evaluate_protocol(
                    protocol,
                    ids,
                    preds,
                    judgments,
                    k=k,
                    min_label=min_label,
                    metrics=metric_names,
                )
                for metric_res in result.values():
                    records.append(
                        {
                            "scope": scope,
                            "fold": fold,
                            "protocol": protocol,
                            "method": method,
                            "metric": metric_res.metric,
                            "k": metric_res.k,
                            "min_label": metric_res.min_label,
                            "value": metric_res.value,
                            "n_total": metric_res.n_total,
                            "n_scored": metric_res.n_scored,
                            "exclusions": metric_res.exclusions,
                            "diagnostics": metric_res.diagnostics,
                        }
                    )
                    frames.append(
                        metric_res.per_request.select(
                            [REQUEST_ID, "value", "status"]
                        ).with_columns(
                            pl.lit(scope).alias("scope"),
                            pl.lit(fold).cast(pl.Int64).alias("fold"),
                            pl.lit(protocol).alias("protocol"),
                            pl.lit(method).alias("method"),
                            pl.lit(metric_res.metric).alias("metric"),
                            pl.lit(metric_res.k).cast(pl.Int64).alias("k"),
                            pl.lit(metric_res.min_label).cast(pl.Int64).alias("min_label"),
                        )
                    )
    return records, frames


def percentile_bootstrap_paired(
    first: pl.DataFrame,
    second: pl.DataFrame,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Парный процентильный bootstrap разности first - second по общим запросам."""
    a = first.filter(
        (pl.col("status") == "scored") & pl.col("value").is_not_null()
    ).select([REQUEST_ID, pl.col("value").alias("a")])
    b = second.filter(
        (pl.col("status") == "scored") & pl.col("value").is_not_null()
    ).select([REQUEST_ID, pl.col("value").alias("b")])
    joined = a.join(b, on=REQUEST_ID, how="inner").sort(REQUEST_ID)
    n = joined.height
    if n == 0:
        return {
            "n_common": 0,
            "mean_diff": None,
            "ci_low": None,
            "ci_high": None,
            "n_boot": int(n_boot),
            "seed": int(seed),
        }
    diffs = (
        joined["a"].cast(pl.Float64) - joined["b"].cast(pl.Float64)
    ).to_numpy()
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diffs[indices].mean(axis=1)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_common": int(n),
        "mean_diff": float(diffs.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def compute_paired_bootstrap(
    per_request: pl.DataFrame,
    methods: list[str],
    *,
    references: tuple[str, ...] = ("bm25", "QuerySoftMax"),
    n_boot: int = 10000,
    seed: int = 42,
) -> list[dict]:
    rows: list[dict] = []
    if per_request.height == 0:
        return rows
    oof = per_request.filter(pl.col("scope") == "oof")
    for (protocol, metric, k), group in oof.group_by(
        ["protocol", "metric", "k"], maintain_order=True
    ):
        available = set(group["method"].unique().to_list())
        for method in methods:
            if method not in available:
                continue
            for reference in references:
                if reference == method or reference not in available:
                    continue
                first = group.filter(pl.col("method") == method)
                second = group.filter(pl.col("method") == reference)
                stats = percentile_bootstrap_paired(
                    first, second, n_boot=n_boot, seed=seed
                )
                rows.append(
                    {
                        "protocol": protocol,
                        "metric": metric,
                        "k": int(k),
                        "method": method,
                        "reference": reference,
                        **stats,
                    }
                )
    rows.sort(
        key=lambda row: (
            row["protocol"],
            row["metric"],
            row["k"],
            row["method"],
            row["reference"],
        )
    )
    return rows


def evaluate_benchmark_oof(
    inputs,
    model_predictions: dict[str, dict[str, pl.DataFrame]],
    cfg,
    *,
    method_order: list[str],
) -> dict:
    methods = ["bm25", *method_order]
    judged_predictions = {
        "bm25": _validate_predictions(
            inputs.bm25_judged_predictions,
            inputs.judgments,
            "bm25/judged_pool",
        )
    }
    full_predictions = {
        "bm25": _validate_predictions(
            inputs.bm25_candidate_predictions,
            inputs.candidates,
            "bm25/full_catalog",
        )
    }
    for method in method_order:
        judged_predictions[method] = _validate_predictions(
            model_predictions[method]["judged_pool"],
            inputs.judgments,
            f"{method}/judged_pool",
        )
        full_predictions[method] = _validate_predictions(
            model_predictions[method]["full_catalog"],
            inputs.candidates,
            f"{method}/full_catalog",
        )
    predictions = {
        "judged_pool": judged_predictions,
        "full_catalog": full_predictions,
    }
    ids = list(inputs.train_ids)
    oof_records, oof_frames = evaluate_predictions(
        ids, inputs.judgments, predictions, cfg.metrics, scope="oof"
    )

    fold_records: list[dict] = []
    fold_frames: list[pl.DataFrame] = []
    n_folds = int(cfg.benchmark.folds)
    for fold in range(n_folds):
        fold_ids = sorted(
            rid for rid in ids if int(inputs.fold_map[rid]) == fold
        )
        if not fold_ids:
            raise ValueError(f"fold {fold} has no requests")
        fold_preds = {
            protocol: {
                method: preds.filter(
                    pl.col(REQUEST_ID).is_in(fold_ids)
                )
                for method, preds in method_preds.items()
            }
            for protocol, method_preds in predictions.items()
        }
        recs, frames = evaluate_predictions(
            fold_ids,
            inputs.judgments,
            fold_preds,
            cfg.metrics,
            scope="fold",
            fold=fold,
        )
        fold_records.extend(recs)
        fold_frames.extend(frames)

    per_request = pl.concat(oof_frames, how="vertical")
    fold_per_request = pl.concat(fold_frames, how="vertical")

    # Recall@K на бюджете кандидатов обязан совпадать у всех сортировок.
    ks = [int(k) for k in cfg.metrics.ks]
    budget_k = int(cfg.retrieval.k)
    recall_k = budget_k if budget_k in ks else None
    if recall_k is None:
        # Для проверки бюджета добавляем расчёт этой глубины отдельно.
        extra_preds = {
            protocol: {
                method: preds for method, preds in method_preds.items()
            }
            for protocol, method_preds in predictions.items()
        }
        # Используем отдельный вызов evaluate_protocol только для recall.
        bm25_res = evaluate_protocol(
            "full_catalog",
            ids,
            full_predictions["bm25"],
            inputs.judgments,
            k=budget_k,
            min_label=int(cfg.metrics.min_label),
            metrics=["recall"],
        )["recall"]
        for method in method_order:
            other = evaluate_protocol(
                "full_catalog",
                ids,
                full_predictions[method],
                inputs.judgments,
                k=budget_k,
                min_label=int(cfg.metrics.min_label),
                metrics=["recall"],
            )["recall"]
            joined = bm25_res.per_request.rename(
                {"value": "bm25", "status": "status_bm25"}
            ).join(
                other.per_request.rename({"value": "other", "status": "status_other"}),
                on=REQUEST_ID,
                how="inner",
            )
            for row in joined.to_dicts():
                same = row["status_bm25"] == row["status_other"] and (
                    (row["bm25"] is None and row["other"] is None)
                    or (
                        row["bm25"] is not None
                        and row["other"] is not None
                        and abs(float(row["bm25"]) - float(row["other"])) <= 1e-12
                    )
                )
                if not same:
                    raise ValueError(
                        f"Recall@{budget_k} differs after ranking for "
                        f"{row['request_id']} ({method})"
                    )
    else:
        recall_rows = per_request.filter(
            (pl.col("scope") == "oof")
            & (pl.col("protocol") == "full_catalog")
            & (pl.col("metric") == "recall")
            & (pl.col("k") == recall_k)
        )
        base = recall_rows.filter(pl.col("method") == "bm25")
        for method in method_order:
            other = recall_rows.filter(pl.col("method") == method)
            joined = base.rename(
                {"value": "bm25", "status": "status_bm25"}
            ).join(
                other.rename({"value": "other", "status": "status_other"}),
                on=REQUEST_ID,
                how="inner",
            )
            for row in joined.to_dicts():
                same = row["status_bm25"] == row["status_other"] and (
                    (row["bm25"] is None and row["other"] is None)
                    or (
                        row["bm25"] is not None
                        and row["other"] is not None
                        and abs(float(row["bm25"]) - float(row["other"])) <= 1e-12
                    )
                )
                if not same:
                    raise ValueError(
                        f"Recall@{recall_k} differs after ranking for "
                        f"{row['request_id']} ({method})"
                    )

    bootstrap = compute_paired_bootstrap(per_request, methods)
    empty_outputs = len(inputs.empty_requests)
    empty_share = empty_outputs / len(ids) if ids else 0.0
    return {
        "records": oof_records,
        "per_request": per_request,
        "fold_records": fold_records,
        "fold_per_request": fold_per_request,
        "bootstrap": bootstrap,
        "methods": methods,
        "empty_outputs": empty_outputs,
        "empty_output_share": empty_share,
    }
