"""Учебные пары 11b: найденные позитивы и две выборки слабых негативов."""

from __future__ import annotations

import time

import polars as pl

from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID

PAIR_COLUMNS = [
    "task",
    "split",
    "source",
    REQUEST_ID,
    ITEM_ID,
    LABEL,
    "pair_kind",
    "negative_method",
    "selection_probability",
    "final_rank",
    "source_score",
    "origin",
    "backfilled",
]
PAIR_SCHEMA = {
    "task": pl.String,
    "split": pl.String,
    "source": pl.String,
    REQUEST_ID: pl.String,
    ITEM_ID: pl.String,
    LABEL: pl.Int64,
    "pair_kind": pl.String,
    "negative_method": pl.String,
    "selection_probability": pl.Float64,
    "final_rank": pl.Int64,
    "source_score": pl.Float64,
    "origin": pl.String,
    "backfilled": pl.Boolean,
}


def build_training_pairs(
    requests: pl.DataFrame,
    judgments: pl.DataFrame,
    candidates: pl.DataFrame,
    *,
    task: str,
    split: str,
    source: str,
    random_negatives: int,
    rank_negatives: int,
    seed: int,
    chunk_size: int,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Собрать пары из одного списка-источника; вернуть пары, статистику, диагностику."""
    if split != "train":
        raise ValueError("sampling requires train split")
    t0 = time.perf_counter()
    cand = candidates.filter(pl.col("source") == source).select(
        [REQUEST_ID, ITEM_ID, "final_rank", "source_score", "origin", "backfilled"]
    )
    goals = judgments.select([REQUEST_ID, ITEM_ID, LABEL]).unique().sort(
        [REQUEST_ID, ITEM_ID]
    )
    positives = cand.join(goals, on=[REQUEST_ID, ITEM_ID], how="inner").with_columns(
        pl.lit(task).alias("task"),
        pl.lit(split).alias("split"),
        pl.lit(source).alias("source"),
        pl.lit("positive").alias("pair_kind"),
        pl.lit("none").alias("negative_method"),
        pl.lit(None, dtype=pl.Float64).alias("selection_probability"),
    )
    valid_ids = positives.select(REQUEST_ID).unique()
    negatives_all = (
        cand.join(valid_ids, on=REQUEST_ID, how="semi")
        .join(goals.select([REQUEST_ID, ITEM_ID]), on=[REQUEST_ID, ITEM_ID], how="anti")
        .with_columns(
            pl.lit(task).alias("task"),
            pl.lit(split).alias("split"),
            pl.lit(source).alias("source"),
            pl.lit(0, dtype=pl.Int64).alias(LABEL),
            pl.lit("weak_negative").alias("pair_kind"),
        )
    )
    neg_counts = (
        negatives_all.group_by(REQUEST_ID).len().rename({"len": "n_negatives_available"})
        if negatives_all.height
        else pl.DataFrame(
            schema={REQUEST_ID: pl.String, "n_negatives_available": pl.Int64}
        )
    )
    if negatives_all.height and random_negatives > 0:
        random = (
            negatives_all.with_columns(
                pl.struct([REQUEST_ID, ITEM_ID])
                .hash(seed=seed)
                .alias("_neg_hash")
            )
            .sort([REQUEST_ID, "_neg_hash", ITEM_ID])
            .with_columns(
                pl.col(ITEM_ID).cum_count().over(REQUEST_ID).alias("_neg_rank")
            )
            .filter(pl.col("_neg_rank") <= random_negatives)
            .join(neg_counts, on=REQUEST_ID, how="left")
            .with_columns(
                pl.min_horizontal(
                    pl.lit(float(random_negatives))
                    / pl.col("n_negatives_available").cast(pl.Float64),
                    pl.lit(1.0),
                ).alias("selection_probability"),
                pl.lit("random_without_replacement").alias("negative_method"),
            )
            .drop(["_neg_hash", "_neg_rank", "n_negatives_available"])
        )
    else:
        random = pl.DataFrame(schema=PAIR_SCHEMA)
    if negatives_all.height and rank_negatives > 0:
        first_by_rank = (
            negatives_all.sort([REQUEST_ID, "final_rank", ITEM_ID])
            .with_columns(
                pl.col(ITEM_ID).cum_count().over(REQUEST_ID).alias("_neg_rank")
            )
            .filter(pl.col("_neg_rank") <= rank_negatives)
            .with_columns(
                pl.lit(None, dtype=pl.Float64).alias("selection_probability"),
                pl.lit("first_by_rank").alias("negative_method"),
            )
            .drop(["_neg_rank"])
        )
    else:
        first_by_rank = pl.DataFrame(schema=PAIR_SCHEMA)
    pairs = pl.concat(
        [
            positives.select(PAIR_COLUMNS),
            random.select(PAIR_COLUMNS),
            first_by_rank.select(PAIR_COLUMNS),
        ],
        how="vertical",
    ).sort([REQUEST_ID, "pair_kind", "negative_method", ITEM_ID])

    # Статистика по каждому запросу, включая группы без цели/позитива/негативов.
    ids = requests.select(REQUEST_ID).sort(REQUEST_ID)
    goals_count = (
        goals.group_by(REQUEST_ID).len().rename({"len": "goals_count"})
        if goals.height
        else pl.DataFrame(schema={REQUEST_ID: pl.String, "goals_count": pl.Int64})
    )
    cand_count = (
        cand.group_by(REQUEST_ID).len().rename({"len": "n_candidates"})
        if cand.height
        else pl.DataFrame(schema={REQUEST_ID: pl.String, "n_candidates": pl.Int64})
    )
    pos_count = (
        positives.group_by(REQUEST_ID).len().rename({"len": "n_positives_found"})
        if positives.height
        else pl.DataFrame(schema={REQUEST_ID: pl.String, "n_positives_found": pl.Int64})
    )
    rand_stats = (
        pairs.filter(pl.col("negative_method") == "random_without_replacement")
        .group_by(REQUEST_ID)
        .agg(
            pl.len().alias("random_taken"),
            pl.col("selection_probability").first().alias("random_probability"),
        )
        if pairs.height
        else pl.DataFrame(
            schema={
                REQUEST_ID: pl.String,
                "random_taken": pl.Int64,
                "random_probability": pl.Float64,
            }
        )
    )
    first_stats = (
        pairs.filter(pl.col("negative_method") == "first_by_rank")
        .group_by(REQUEST_ID)
        .len()
        .rename({"len": "first_taken"})
        if pairs.height
        else pl.DataFrame(schema={REQUEST_ID: pl.String, "first_taken": pl.Int64})
    )
    stats = (
        ids.join(cand_count, on=REQUEST_ID, how="left")
        .join(goals_count, on=REQUEST_ID, how="left")
        .join(pos_count, on=REQUEST_ID, how="left")
        .join(rand_stats, on=REQUEST_ID, how="left")
        .join(first_stats, on=REQUEST_ID, how="left")
        .with_columns(
            pl.col("n_candidates").fill_null(0).cast(pl.Int64),
            pl.col("goals_count").fill_null(0).cast(pl.Int64),
            pl.col("n_positives_found").fill_null(0).cast(pl.Int64),
            # Наличие слабых негативов и включение в обучающую выборку различны.
            (pl.col("n_candidates").cast(pl.Int64).fill_null(0)
             - pl.col("n_positives_found").cast(pl.Int64).fill_null(0))
            .alias("n_negatives_available"),
            pl.col("random_taken").fill_null(0).cast(pl.Int64),
            pl.col("first_taken").fill_null(0).cast(pl.Int64),
            pl.col("random_probability").fill_null(0.0).cast(pl.Float64),
        )
        .with_columns(
            (pl.col("goals_count") > 0).alias("had_target"),
            (pl.col("n_positives_found") > 0).alias("had_found_positive"),
            (
                (pl.col("n_positives_found") > 0)
                & (pl.col("n_negatives_available") == 0)
            ).alias("found_positive_without_negatives"),
            pl.lit("first_by_rank_ascending_final_rank_tie_item_id").alias(
                "deterministic_rule"
            ),
            pl.lit(
                "random_without_replacement: lowest deterministic hash(seed) of (request_id,item_id), tie item_id"
            ).alias("random_rule"),
        )
        .sort(REQUEST_ID)
    )
    diagnostics = {
        "task": task,
        "split": split,
        "source": source,
        "seed": int(seed),
        "random_negatives_max": int(random_negatives),
        "rank_negatives_max": int(rank_negatives),
        "random_method": "random_without_replacement",
        "random_rule": (
            "lowest deterministic Polars hash(seed) of (request_id,item_id), "
            "tie ascending item_id; inclusion probability min(1,k/N_available)"
        ),
        "deterministic_method": "first_by_rank",
        "deterministic_rule": "first min(k,N) weak negatives by final_rank ascending, tie item_id ascending",
        "n_requests": int(stats.height),
        "n_without_target": int(stats.filter(~pl.col("had_target")).height),
        "n_with_target": int(stats.filter(pl.col("had_target")).height),
        "n_with_found_positive": int(stats.filter(pl.col("had_found_positive")).height),
        "n_with_target_but_no_found_positive": int(
            stats.filter(pl.col("had_target") & ~pl.col("had_found_positive")).height
        ),
        "n_with_found_positive_but_no_negatives": int(
            stats.filter(pl.col("found_positive_without_negatives")).height
        ),
        "n_positives_found_total": int(positives.height),
        "n_random_pairs": int(
            pairs.filter(pl.col("negative_method") == "random_without_replacement").height
        )
        if pairs.height
        else 0,
        "n_first_by_rank_pairs": int(
            pairs.filter(pl.col("negative_method") == "first_by_rank").height
        )
        if pairs.height
        else 0,
        "chunk_size": int(chunk_size),
        "timings": {"sample_sec": time.perf_counter() - t0},
    }
    return pairs, stats, diagnostics


def select_training_variant(pairs: pl.DataFrame, method: str) -> pl.DataFrame:
    """Общие позитивы и ровно один вариант слабых негативов для одной выдачи."""
    if method not in ("random_without_replacement", "first_by_rank"):
        raise ValueError("unknown negative method")
    if pairs.filter(pl.col("split").is_null() | (pl.col("split") != "train")).height:
        raise ValueError("training requires train split")
    selected = pairs.filter(
        (pl.col("pair_kind") == "positive") |
        ((pl.col("pair_kind") == "weak_negative") & (pl.col("negative_method") == method))
    )
    if selected.select([REQUEST_ID, ITEM_ID]).n_unique() != selected.height:
        raise ValueError("duplicate training pair within one variant")
    return selected.sort([REQUEST_ID, "final_rank", ITEM_ID])
