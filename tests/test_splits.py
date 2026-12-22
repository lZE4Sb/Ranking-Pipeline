"""Проверки разбиений: детерминизм, целостность групп, debug и распространение."""

import polars as pl
import pytest

from src.data import (
    assign_splits,
    attach_split,
    make_synthetic_dataset,
    validate_request_splits,
    validate_split_groups,
)


def _write_groups(n_groups: int, repeats: int) -> pl.DataFrame:
    request_ids = []
    phrases = []
    for g in range(n_groups):
        for r in range(repeats):
            request_ids.append(f"r{g}_{r}")
            phrases.append(f" phrase {g} ")
    return pl.DataFrame({"request_id": request_ids, "query_text": phrases})


def test_split_is_deterministic_after_row_shuffle():
    requests = _write_groups(n_groups=20, repeats=1)
    first = assign_splits(requests, seed=42)
    shuffled = requests.reverse()
    second = assign_splits(shuffled, seed=42)
    assert first.sort("request_id").equals(second.sort("request_id"))

    other_seed = assign_splits(requests, seed=43)
    assert not first.sort("request_id").equals(other_seed.sort("request_id"))


def test_all_requests_assigned_once_and_groups_do_not_intersect():
    requests = _write_groups(n_groups=10, repeats=3)
    splits = assign_splits(requests, seed=42)

    assert splits.height == requests.height
    assert splits["request_id"].n_unique() == requests.height
    assert set(splits["split"].unique().to_list()) <= {"train", "validation", "test"}

    merged = requests.join(splits, on="request_id")
    per_group_splits = merged.group_by("query_text").agg(
        pl.col("split").n_unique().alias("n_splits")
    )
    assert per_group_splits["n_splits"].max() == 1


def test_duplicate_phrases_are_grouped_together():
    ds = make_synthetic_dataset()
    splits = assign_splits(ds.requests, seed=42)
    r1 = splits.filter(pl.col("request_id") == "r1")["split"][0]
    r2 = splits.filter(pl.col("request_id") == "r2")["split"][0]
    assert r1 == r2


def test_debug_keeps_whole_groups_and_at_least_one_per_split():
    # 15 фраз x 3 запроса -> в validation/test по 3 группы,
    # поэтому 10% округлились бы в 0 групп без нижней границы 1.
    requests = _write_groups(n_groups=15, repeats=3)
    normal = assign_splits(requests, seed=42)
    debug = assign_splits(requests, seed=42, debug=True, debug_fraction=0.1)

    assert debug.height < normal.height
    assert debug["request_id"].n_unique() == debug.height

    # debug — подмножество того же разбиения с совпадающими сплитами
    joined = debug.join(normal, on="request_id", suffix="_normal")
    assert (joined["split"] == joined["split_normal"]).all()

    merged = requests.join(debug, on="request_id")
    for split in ("train", "validation", "test"):
        part = merged.filter(pl.col("split") == split)
        assert part.height > 0
        assert part["query_text"].n_unique() >= 1
        # каждая фраза в этом сплите представлена всеми 3 своими запросами
        counts = part.group_by("query_text").len()
        assert set(counts["len"].to_list()) == {3}

    # ни одна группа не обрезана: у каждой оставленной фразы есть все повторы
    all_counts = requests.join(debug, on="request_id").group_by("query_text").len()
    assert set(all_counts["len"].to_list()) == {3}


def test_too_few_groups_raises_clear_error():
    requests = pl.DataFrame(
        {
            "request_id": ["r1", "r2"],
            "query_text": ["same phrase", "same phrase"],
        }
    )
    with pytest.raises(ValueError, match="not enough groups"):
        assign_splits(requests, seed=42)


def test_propagation_to_candidates_judgments_and_shared_catalog():
    ds = make_synthetic_dataset()
    splits = assign_splits(ds.requests, seed=42)
    candidates = attach_split(ds.candidates, splits)
    judgments = attach_split(ds.judgments, splits)

    assert "split" in candidates.columns and "split" in judgments.columns
    assert "split" not in ds.catalog.columns

    mapping = dict(splits.select(["request_id", "split"]).iter_rows())
    assert all(row_split == mapping[rid] for rid, row_split in zip(
        candidates["request_id"], candidates["split"]
    ))
    assert all(row_split == mapping[rid] for rid, row_split in zip(
        judgments["request_id"], judgments["split"]
    ))
    assert candidates.height == ds.candidates.height
    assert judgments.height == ds.judgments.height


def test_empty_output_and_missed_positive_preserved():
    ds = make_synthetic_dataset()
    splits = assign_splits(ds.requests, seed=42)
    candidates = attach_split(ds.candidates, splits)
    judgments = attach_split(ds.judgments, splits)

    # у r3 нет кандидатов, но есть положительная оценка вне кандидатов
    assert splits.filter(pl.col("request_id") == "r3").height == 1
    assert candidates.filter(pl.col("request_id") == "r3").height == 0
    r3_judgments = judgments.filter(pl.col("request_id") == "r3")
    assert r3_judgments["label"].to_list() == [2]
    assert r3_judgments["item_id"].to_list() == ["i10"]

    # пропущенная положительная пара отсутствует среди кандидатов
    candidate_pairs = set(
        candidates.select(["request_id", "item_id"]).iter_rows()
    )
    assert ("r3", "i10") not in candidate_pairs


def test_split_map_validation_rejects_duplicates_nulls_and_mismatches():
    requests = pl.DataFrame(
        {"request_id": ["q1", "q2"], "query_text": ["a", "b"]}
    )
    good = pl.DataFrame(
        {"request_id": ["q1", "q2"], "split": ["train", "validation"]}
    )
    validate_split_groups(requests, good)

    dup = pl.DataFrame(
        {"request_id": ["q1", "q1"], "split": ["train", "validation"]}
    )
    with pytest.raises(ValueError, match="unique"):
        validate_request_splits(requests, dup)

    nulls = pl.DataFrame(
        {"request_id": ["q1", "q2"], "split": ["train", None]},
        schema={"request_id": pl.String, "split": pl.String},
    )
    with pytest.raises(ValueError, match="null"):
        validate_request_splits(requests, nulls)

    missing = pl.DataFrame(
        {"request_id": ["q1"], "split": ["train"]},
        schema={"request_id": pl.String, "split": pl.String},
    )
    with pytest.raises(ValueError, match="match requests"):
        validate_request_splits(requests, missing)

    unknown_split = pl.DataFrame(
        {"request_id": ["q1", "q2"], "split": ["train", "holdout"]}
    )
    with pytest.raises(ValueError, match="unknown split"):
        validate_request_splits(requests, unknown_split)


def test_debug_drops_groups_from_candidates_and_judgments():
    ds = make_synthetic_dataset()
    normal = assign_splits(ds.requests, seed=42)
    debug = assign_splits(ds.requests, seed=42, debug=True, debug_fraction=0.1)
    kept = set(debug["request_id"].to_list())

    candidates = attach_split(ds.candidates, debug)
    judgments = attach_split(ds.judgments, debug)
    assert set(candidates["request_id"].unique().to_list()) <= kept
    assert set(judgments["request_id"].unique().to_list()) <= kept
    assert normal.height >= debug.height
