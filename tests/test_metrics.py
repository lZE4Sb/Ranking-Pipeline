"""Проверки метрик ранжирования: ручные примеры, протоколы и валидация."""

import math

import polars as pl
import pytest

from src.data import assign_splits, attach_split, make_synthetic_dataset
from src.metrics import (
    evaluate_metrics,
    evaluate_protocol,
    judged_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)

PRED_SCHEMA = {
    "request_id": pl.String,
    "item_id": pl.String,
    "score": pl.Float64,
}
JUDG_SCHEMA = {
    "request_id": pl.String,
    "item_id": pl.String,
    "label": pl.Int64,
}


def _manual_example_1():
    request_ids = ["A", "B", "C"]
    judgments = pl.DataFrame(
        {
            "request_id": ["A", "A", "B", "C"],
            "item_id": ["x", "y", "z", "w"],
            "label": [2, 1, 2, 0],
        },
        schema=JUDG_SCHEMA,
    )
    predictions = pl.DataFrame(
        {
            "request_id": ["A", "A", "C"],
            "item_id": ["u", "x", "w"],
            "score": [2.0, 1.0, 1.0],
        },
        schema=PRED_SCHEMA,
    )
    return request_ids, predictions, judgments


def test_manual_example_1_table():
    request_ids, predictions, judgments = _manual_example_1()

    recall = recall_at_k(request_ids, predictions, judgments, 2, min_label=1)
    mrr = mrr_at_k(request_ids, predictions, judgments, 2, min_label=1)
    judged = judged_at_k(request_ids, predictions, judgments, 2)

    by_id = {
        r.metric: dict(
            zip(r.per_request["request_id"], r.per_request["value"])
        )
        for r in (recall, mrr, judged)
    }
    assert by_id["recall"]["A"] == pytest.approx(0.5)
    assert by_id["recall"]["B"] == pytest.approx(0.0)
    assert by_id["recall"]["C"] is None
    assert by_id["mrr"]["A"] == pytest.approx(0.5)
    assert by_id["mrr"]["B"] == pytest.approx(0.0)
    assert by_id["mrr"]["C"] is None
    assert by_id["judged"]["A"] == pytest.approx(0.5)
    assert by_id["judged"]["B"] is None
    assert by_id["judged"]["C"] == pytest.approx(1.0)

    assert recall.value == pytest.approx(0.25)
    assert mrr.value == pytest.approx(0.25)
    assert judged.value == pytest.approx(0.75)
    assert recall.n_total == 3 and recall.n_scored == 2
    assert recall.exclusions == {"no_known_positives": 1}
    assert judged.n_scored == 2
    assert judged.exclusions == {"empty_output": 1}
    assert judged.diagnostics["empty_outputs"] == 1
    assert judged.diagnostics["mean_actual_length"] == pytest.approx(1.0)
    # порог сохраняется в имени результата
    assert "min_label=1" in recall.name

    strict = recall_at_k(request_ids, predictions, judgments, 2, min_label=2)
    assert strict.value == pytest.approx(0.5)

    # Удаление пустого B меняет среднее.
    without_b = recall_at_k(["A", "C"], predictions, judgments, 2, min_label=1)
    assert without_b.value != pytest.approx(0.25)

    # Удаление неразмеченного u поднимает Judged у A до 1.
    no_u = predictions.filter(pl.col("item_id") != "u")
    judged_no_u = judged_at_k(request_ids, no_u, judgments, 2)
    assert judged_no_u.value != pytest.approx(0.75)


def test_manual_example_2_ndcg():
    judgments = pl.DataFrame(
        {
            "request_id": ["A", "A", "A"],
            "item_id": ["a", "b", "c"],
            "label": [1, 2, 0],
        },
        schema=JUDG_SCHEMA,
    )
    predictions = pl.DataFrame(
        {
            "request_id": ["A", "A", "A"],
            "item_id": ["a", "b", "c"],
            "score": [3.0, 2.0, 1.0],
        },
        schema=PRED_SCHEMA,
    )
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    result = ndcg_at_k(["A"], predictions, judgments, 2)
    assert result.value == pytest.approx(expected, rel=1e-6)
    assert result.value == pytest.approx(0.796708, abs=1e-6)

    ideal = pl.DataFrame(
        {
            "request_id": ["A", "A", "A"],
            "item_id": ["b", "a", "c"],
            "score": [3.0, 2.0, 1.0],
        },
        schema=PRED_SCHEMA,
    )
    assert ndcg_at_k(["A"], ideal, judgments, 2).value == pytest.approx(1.0)

    zero_group = pl.DataFrame(
        {
            "request_id": ["Z", "Z"],
            "item_id": ["p", "q"],
            "label": [0, 0],
        },
        schema=JUDG_SCHEMA,
    )
    zero_pred = pl.DataFrame(
        {
            "request_id": ["Z", "Z"],
            "item_id": ["p", "q"],
            "score": [2.0, 1.0],
        },
        schema=PRED_SCHEMA,
    )
    zero = ndcg_at_k(["Z"], zero_pred, zero_group, 2)
    assert zero.value is None
    assert zero.exclusions == {"zero_idcg": 1}


def test_ndcg_requires_identical_pairs():
    judgments = pl.DataFrame(
        {
            "request_id": ["A", "A"],
            "item_id": ["a", "b"],
            "label": [1, 0],
        },
        schema=JUDG_SCHEMA,
    )
    missing_pred = pl.DataFrame(
        {"request_id": ["A"], "item_id": ["a"], "score": [1.0]},
        schema=PRED_SCHEMA,
    )
    with pytest.raises(ValueError, match="identical"):
        ndcg_at_k(["A"], missing_pred, judgments, 2)

    extra_pred = pl.DataFrame(
        {
            "request_id": ["A", "A", "A"],
            "item_id": ["a", "b", "c"],
            "score": [3.0, 2.0, 1.0],
        },
        schema=PRED_SCHEMA,
    )
    with pytest.raises(ValueError, match="identical"):
        ndcg_at_k(["A"], extra_pred, judgments, 2)


def test_existing_synthetic_validation_r3():
    ds = make_synthetic_dataset(seed=42)
    splits = assign_splits(ds.requests, seed=42)
    candidates = attach_split(ds.candidates, splits)
    judgments = attach_split(ds.judgments, splits)

    ids = splits.filter(pl.col("split") == "validation")["request_id"].to_list()
    assert ids == ["r3"]
    predictions = candidates.filter(pl.col("split") == "validation").select(
        ["request_id", "item_id", "score"]
    )
    judgments = judgments.filter(pl.col("split") == "validation")

    recall = recall_at_k(ids, predictions, judgments, 2, min_label=1)
    mrr = mrr_at_k(ids, predictions, judgments, 2, min_label=1)
    judged = judged_at_k(ids, predictions, judgments, 2)

    assert recall.value == pytest.approx(0.0)
    assert mrr.value == pytest.approx(0.0)
    assert judged.value is None
    assert judged.n_scored == 0
    assert judged.exclusions == {"empty_output": 1}
    assert judged.diagnostics["empty_outputs"] == 1


def test_metrics_reject_bad_inputs():
    request_ids, predictions, judgments = _manual_example_1()

    for bad_k in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            recall_at_k(request_ids, predictions, judgments, bad_k)

    dup = predictions.vstack(predictions.head(1))
    with pytest.raises(ValueError, match="unique"):
        recall_at_k(request_ids, dup, judgments, 2)

    unknown = predictions.with_columns(
        pl.when(pl.col("request_id") == "A")
        .then(pl.lit("UNKNOWN"))
        .otherwise(pl.col("request_id"))
        .alias("request_id")
    )
    with pytest.raises(ValueError, match="unknown request_id"):
        recall_at_k(request_ids, unknown, judgments, 2)

    for bad_score in (float("nan"), float("inf"), None):
        bad = predictions.with_columns(
            pl.Series("score", [bad_score] + predictions["score"].to_list()[1:], dtype=pl.Float64)
        )
        with pytest.raises(ValueError):
            recall_at_k(request_ids, bad, judgments, 2)

    dup_judg = judgments.vstack(judgments.head(1))
    with pytest.raises(ValueError, match="unique"):
        recall_at_k(request_ids, predictions, dup_judg, 2)


def test_ndcg_rejects_nonfinite_gain_sums():
    judgments = pl.DataFrame(
        {
            "request_id": ["A", "A", "A", "A"],
            "item_id": ["a", "b", "c", "d"],
            "label": [1023, 1023, 1023, 1023],
        },
        schema=JUDG_SCHEMA,
    )
    predictions = pl.DataFrame(
        {
            "request_id": ["A", "A", "A", "A"],
            "item_id": ["a", "b", "c", "d"],
            "score": [4.0, 3.0, 2.0, 1.0],
        },
        schema=PRED_SCHEMA,
    )
    with pytest.raises(ValueError, match="overflow"):
        ndcg_at_k(["A"], predictions, judgments, 4)


def test_protocols_are_separate():
    request_ids, predictions, judgments = _manual_example_1()
    full = evaluate_protocol(
        "full_catalog", request_ids, predictions, judgments, k=2, min_label=1
    )
    assert set(full) == {"recall", "mrr", "judged"}

    with pytest.raises(ValueError, match="not allowed"):
        evaluate_protocol(
            "full_catalog", request_ids, predictions, judgments, k=2, metrics=["ndcg"]
        )

    with pytest.raises(ValueError, match="not allowed"):
        evaluate_protocol(
            "judged_pool", request_ids, predictions, judgments, k=2, metrics=["recall"]
        )

    with pytest.raises(ValueError, match="one split"):
        split_preds = predictions.with_columns(
            pl.Series("split", ["train", "test", "train"])
        )
        recall_at_k(request_ids, split_preds, judgments, 2)


def test_robustness_edge_cases():
    # одинаковые score: сортировка по item_id, порядок строк не влияет
    judgments = pl.DataFrame(
        {
            "request_id": ["A", "A"],
            "item_id": ["a", "b"],
            "label": [0, 1],
        },
        schema=JUDG_SCHEMA,
    )
    preds = pl.DataFrame(
        {
            "request_id": ["A", "A"],
            "item_id": ["a", "b"],
            "score": [1.0, 1.0],
        },
        schema=PRED_SCHEMA,
    )
    first = recall_at_k(["A"], preds, judgments, 1, min_label=1)
    shuffled = recall_at_k(["A"], preds.reverse(), judgments, 1, min_label=1)
    assert first.value == pytest.approx(0.0)
    assert shuffled.value == pytest.approx(0.0)

    # K больше размера группы
    big_k = recall_at_k(
        ["A"],
        pl.DataFrame(
            {"request_id": ["A"], "item_id": ["b"], "score": [1.0]},
            schema=PRED_SCHEMA,
        ),
        judgments,
        10,
        min_label=1,
    )
    assert big_k.value == pytest.approx(1.0)

    # пустой split с известной схемой
    empty_preds = pl.DataFrame(schema=PRED_SCHEMA)
    empty_judg = pl.DataFrame(schema=JUDG_SCHEMA)
    for name in ("recall", "mrr", "judged", "ndcg"):
        res = evaluate_metrics(
            [name], [], empty_preds, empty_judg, k=2, min_label=1
        )[name]
        assert res.value is None
        assert res.n_total == 0 and res.n_scored == 0
        assert res.per_request.height == 0

    # один и тот же товар в разных запросах допустим
    cross_preds = pl.DataFrame(
        {
            "request_id": ["A", "B"],
            "item_id": ["x", "x"],
            "score": [1.0, 1.0],
        },
        schema=PRED_SCHEMA,
    )
    cross_judg = pl.DataFrame(
        {
            "request_id": ["A", "B"],
            "item_id": ["x", "x"],
            "label": [1, 1],
        },
        schema=JUDG_SCHEMA,
    )
    cross = recall_at_k(["A", "B"], cross_preds, cross_judg, 2)
    assert cross.value == pytest.approx(1.0)
    assert cross.n_scored == 2

    # все запросы исключены
    zero_judg = pl.DataFrame(
        {
            "request_id": ["A", "B"],
            "item_id": ["x", "y"],
            "label": [0, 0],
        },
        schema=JUDG_SCHEMA,
    )
    zero_preds = pl.DataFrame(
        {
            "request_id": ["A", "B"],
            "item_id": ["x", "y"],
            "score": [1.0, 1.0],
        },
        schema=PRED_SCHEMA,
    )
    all_excluded = recall_at_k(["A", "B"], zero_preds, zero_judg, 2)
    assert all_excluded.value is None
    assert all_excluded.n_scored == 0
    assert all_excluded.exclusions == {"no_known_positives": 2}
    zero_ndcg = ndcg_at_k(["A", "B"], zero_preds, zero_judg, 2)
    assert zero_ndcg.value is None
    assert zero_ndcg.exclusions == {"zero_idcg": 2}
