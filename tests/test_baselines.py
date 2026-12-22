"""Проверки детерминированных baseline-оценок."""

import polars as pl
import pytest

from main import load_config, prepare_dataset, run_baselines
from src.baselines import (
    constant_scores,
    existing_scores,
    make_baseline,
    random_scores,
)

CAND_SCHEMA = {
    "request_id": pl.String,
    "item_id": pl.String,
    "score": pl.Float64,
}


def _candidates():
    return pl.DataFrame(
        {
            "request_id": ["A", "A", "B"],
            "item_id": ["x", "y", "x"],
            "score": [0.3, 0.1, 0.9],
        },
        schema=CAND_SCHEMA,
    )


def test_constant_scores_deterministic_and_no_label():
    candidates = _candidates()
    first = constant_scores(candidates, value=0.5)
    second = constant_scores(candidates.reverse(), value=0.5)
    assert first.equals(second)
    assert first["score"].to_list() == [0.5, 0.5, 0.5]
    assert first.columns == ["request_id", "item_id", "score"]

    with_label = candidates.with_columns(pl.lit(1).alias("label"))
    with pytest.raises(ValueError, match="label"):
        constant_scores(with_label)

    with pytest.raises(ValueError):
        constant_scores(candidates, value=float("nan"))


def test_random_scores_deterministic_under_row_shuffle():
    candidates = _candidates()
    first = random_scores(candidates, seed=7)
    shuffled = random_scores(candidates.reverse(), seed=7)
    assert first.equals(shuffled)

    other_seed = random_scores(candidates, seed=8)
    assert not first.equals(other_seed)


def test_existing_scores_uses_column():
    candidates = _candidates()
    result = existing_scores(candidates)
    assert result.sort(["request_id", "item_id"]).equals(
        candidates.sort(["request_id", "item_id"])
    )

    custom = candidates.rename({"score": "custom"})
    from_custom = existing_scores(custom, score_col="custom")
    assert from_custom.sort(["request_id", "item_id"]).equals(
        candidates.sort(["request_id", "item_id"])
    )

    with pytest.raises(ValueError, match="label"):
        existing_scores(candidates, score_col="label")
    with pytest.raises(ValueError, match="missing"):
        existing_scores(candidates, score_col="missing")


def test_make_baseline_dispatch_and_duplicates():
    candidates = _candidates()
    assert make_baseline("constant", candidates).equals(constant_scores(candidates))
    assert make_baseline("random", candidates, seed=1).equals(
        random_scores(candidates, seed=1)
    )
    assert make_baseline("existing", candidates).equals(existing_scores(candidates))
    with pytest.raises(ValueError, match="unknown baseline"):
        make_baseline("nope", candidates)

    dup = candidates.vstack(candidates.head(1))
    with pytest.raises(ValueError, match="unique"):
        constant_scores(dup)


def test_run_baselines_rejects_changed_split_params():
    cfg = load_config()
    prepared = prepare_dataset(cfg)
    cfg.data.split.debug_fraction = 0.2
    with pytest.raises(ValueError, match="debug_fraction"):
        run_baselines(cfg, prepared)


def test_main_baseline_summary_reproducible_and_r3():
    cfg = load_config()
    first = run_baselines(cfg)
    second = run_baselines(cfg)

    required = {
        "split",
        "baseline",
        "protocol",
        "metric",
        "k",
        "min_label",
        "value",
        "n_total",
        "n_scored",
        "exclusions",
        "diagnostics",
        "per_request",
    }
    for row in first:
        assert required <= set(row)

    assert len(first) == len(second)
    for left, right in zip(first, second):
        assert {k: v for k, v in left.items() if k != "per_request"} == {
            k: v for k, v in right.items() if k != "per_request"
        }
        assert left["per_request"].equals(right["per_request"])

    validation = [
        row
        for row in first
        if row["split"] == "validation"
        and row["baseline"] == "constant"
        and row["k"] == 2
    ]
    by_metric = {row["metric"]: row for row in validation}
    assert by_metric["recall"]["value"] == pytest.approx(0.0)
    assert by_metric["mrr"]["value"] == pytest.approx(0.0)
    assert by_metric["judged"]["value"] is None
    # judged_pool на полной разметке r3 даёт идеальный NDCG
    assert by_metric["ndcg"]["value"] == pytest.approx(1.0)
    assert by_metric["recall"]["protocol"] == "full_catalog"
    assert by_metric["ndcg"]["protocol"] == "judged_pool"
    assert by_metric["recall"]["min_label"] == 1
    assert by_metric["judged"]["min_label"] is None
    assert by_metric["ndcg"]["min_label"] is None
    assert by_metric["judged"]["exclusions"] == {"empty_output": 1}
