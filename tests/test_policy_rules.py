"""Тесты 10a: доступность, история, жёсткие запреты, добор и MMR."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from src.policies.policy import (
    AdmissibilityContext,
    Candidate,
    HistoryIndex,
    MissingStatusError,
    Restrictions,
    apply_diversity_policy,
    check_admissibility,
    live_rank,
    normalize_text,
    parse_restrictions,
    to_candidates,
)


def _restrictions(**overrides):
    base = dict(
        availability_enabled=False,
        availability_on_missing="exclude",
        forbidden_pairs_enabled=False,
        source_item_exclusion_enabled=False,
        history_rules=(),
    )
    base.update(overrides)
    return Restrictions(**base)


def test_normalization_nfkc_casefold_and_whitespace():
    assert normalize_text("  Straße\u00a0  \tABC ") == "strasse abc"
    assert normalize_text("ＡＢＣ   Café\u3000Bar") == "abc café bar"
    assert normalize_text(None) == ""


def test_history_rules_separate_modes_cooldown_boundary_and_as_of():
    events = [
        ("u1", "v", "viewed", 10),
        ("u1", "v", "viewed", 20),
        ("u1", "p", "purchased", 15),
        ("u1", "p", "purchased", 30),
        ("u1", "both", "viewed", 25),
        ("u1", "both", "purchased", 10),
        ("u1", "future", "viewed", 50),
        ("u1", "eq", "viewed", 25),
        ("u1", "boundary", "viewed", 20),
    ]
    rules = _restrictions(
        history_rules=(("viewed", "cooldown", 10.0), ("purchased", "exclude", None))
    )
    idx = HistoryIndex(events)
    # same user, different as_of per request
    assert not check_admissibility(
        "r1", "v", rules, history=idx, user_id="u1", as_of=25
    ).allowed  # age 5 < 10
    assert check_admissibility(
        "r2", "v", rules, history=idx, user_id="u1", as_of=30
    ).allowed  # age == 10 allowed at boundary
    assert check_admissibility(
        "r3", "v", rules, history=idx, user_id="u1", as_of=40
    ).allowed
    assert check_admissibility(
        "r4", "boundary", rules, history=idx, user_id="u1", as_of=29
    ).reason == "history_viewed_cooldown"
    assert check_admissibility(
        "r5", "boundary", rules, history=idx, user_id="u1", as_of=30
    ).allowed
    # events at ts == as_of are not used (only ts < as_of)
    assert check_admissibility(
        "r6", "eq", rules, history=idx, user_id="u1", as_of=25
    ).allowed
    assert check_admissibility(
        "r7", "eq", rules, history=idx, user_id="u1", as_of=26
    ).reason == "history_viewed_cooldown"
    # purchased exclude blocks repeated purchase and conflicts with viewed
    assert check_admissibility(
        "r8", "p", rules, history=idx, user_id="u1", as_of=40
    ).reason == "history_purchased_exclude"
    assert check_admissibility(
        "r9", "both", rules, history=idx, user_id="u1", as_of=40
    ).reason == "history_purchased_exclude"
    # future event ignored, unknown user/item and empty history allowed
    assert check_admissibility(
        "r10", "future", rules, history=idx, user_id="u1", as_of=40
    ).allowed
    assert check_admissibility(
        "r11", "v", rules, history=idx, user_id="unknown", as_of=25
    ).allowed
    assert check_admissibility(
        "r12", "unknown", rules, history=idx, user_id="u1", as_of=25
    ).allowed
    assert check_admissibility(
        "r13", "v", rules, history=HistoryIndex(), user_id="u1", as_of=25
    ).allowed
    # Polars events input accepted
    df = pl.DataFrame(
        events,
        schema={
            "user_id": pl.String,
            "item_id": pl.String,
            "event_type": pl.String,
            "ts": pl.Int64,
        },
        orient="row",
    )
    assert not check_admissibility(
        "r14", "v", rules, history=df, user_id="u1", as_of=29
    ).allowed
    # active history requires as_of
    with pytest.raises(ValueError, match="as_of"):
        check_admissibility("r15", "v", rules, history=idx, user_id="u1")
    # allow mode ignores events
    allow_rules = _restrictions(
        history_rules=(("viewed", "allow", None), ("purchased", "allow", None))
    )
    assert check_admissibility(
        "r16", "p", allow_rules, history=idx, user_id="u1", as_of=40
    ).allowed


def test_availability_forbidden_source_items_unknown_and_conflicts():
    rare = "unavailable"
    avail = {
        "r1": {"i1": "available", "i2": rare, "i3": None},
        "i4": True,
        "i5": False,
    }
    r_exclude = _restrictions(
        availability_enabled=True, availability_on_missing="exclude"
    )
    assert check_admissibility("r1", "i1", r_exclude, availability=avail).allowed
    assert check_admissibility("r1", "i2", r_exclude, availability=avail).reason == "unavailable"
    assert check_admissibility("r1", "i3", r_exclude, availability=avail).reason == "unknown_status"
    assert check_admissibility("r2", "i6", r_exclude, availability=avail).reason == "unknown_status"
    assert check_admissibility("r2", "i4", r_exclude, availability=avail).allowed
    assert check_admissibility("r2", "i5", r_exclude, availability=avail).reason == "unavailable"
    r_error = _restrictions(
        availability_enabled=True, availability_on_missing="error"
    )
    with pytest.raises(MissingStatusError):
        check_admissibility("r1", "i3", r_error, availability=avail)
    with pytest.raises(MissingStatusError):
        check_admissibility("r2", "i6", r_error, availability=avail)

    r_pair = _restrictions(forbidden_pairs_enabled=True)
    assert check_admissibility(
        "r1", "i1", r_pair, prohibited_pairs={("r1", "i1")}
    ).reason == "forbidden_pair"
    assert check_admissibility(
        "r1", "i2", r_pair, prohibited_pairs={("r1", "i1")}
    ).allowed

    r_source = _restrictions(source_item_exclusion_enabled=True)
    assert check_admissibility(
        "r1", "i1", r_source, source_items={"r1": {"i1"}}
    ).reason == "source_item"
    assert check_admissibility(
        "r1", "i2", r_source, source_items={"r1": {"i1"}}
    ).allowed
    assert check_admissibility(
        "r2", "i1", r_source, source_items={"i1"}
    ).reason == "source_item"

    # multiple applicable restrictions: any blocking restriction wins
    conflict = _restrictions(
        availability_enabled=True,
        availability_on_missing="exclude",
        forbidden_pairs_enabled=True,
        source_item_exclusion_enabled=True,
        history_rules=(("purchased", "exclude", None),),
    )
    decision = check_admissibility(
        "r1",
        "i2",
        conflict,
        availability=avail,
        prohibited_pairs={("r1", "i2")},
        source_items={"r1": {"i2"}},
        history=[("u", "i2", "purchased", 1)],
        user_id="u",
        as_of=10,
    )
    assert not decision.allowed and decision.reason == "unavailable"
    # disabled rules do not require data
    assert check_admissibility("r1", "x", _restrictions()).allowed


class RecordingScorer:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def __call__(self, pairs):
        self.calls.append(list(pairs))
        return {pair: self.scores[pair[1]] for pair in pairs}


def test_live_rank_filters_before_scoring_and_final_availability_backfill():
    candidates = [
        {"item_id": item_id, "source_rank": pos}
        for pos, item_id in enumerate(["a", "b", "c", "d", "e", "f"], start=1)
    ]
    restrictions = _restrictions(
        availability_enabled=True, availability_on_missing="exclude"
    )
    pre_avail = {
        "r1": {
            "a": "unavailable",
            "b": "available",
            "c": "available",
            "d": "available",
            "e": "available",
            "f": "available",
        }
    }
    scorer = RecordingScorer({"b": 1.0, "c": 3.0, "d": 2.0})
    ctx = AdmissibilityContext(availability=pre_avail)
    out = live_rank(
        "r1",
        candidates,
        scorer,
        restrictions=restrictions,
        context=ctx,
        top_k=2,
        head_limit=3,
    )
    # blocked 'a' is never passed to the expensive scorer; head refilled to 3
    assert scorer.calls == [[("r1", "b"), ("r1", "c"), ("r1", "d")]]
    assert [row["item_id"] for row in out.selected] == ["c", "d"]
    assert [row["final_rank"] for row in out.selected] == [1, 2]
    assert out.hard_violations == 0
    assert any(
        row["item_id"] == "a"
        and row["action"] == "skipped_pre"
        and row["reason"] == "unavailable"
        for row in out.log
    )

    # availability changes between scoring and final selection
    final_avail = {
        "r1": {
            "b": "unavailable",
            "c": "available",
            "d": "unavailable",
            "e": "available",
            "f": "unavailable",
        }
    }
    out2 = live_rank(
        "r1",
        candidates,
        scorer,
        restrictions=restrictions,
        context=ctx,
        final_context=AdmissibilityContext(availability=final_avail),
        top_k=3,
        head_limit=3,
    )
    # head ranked c(3), d(2), b(1); final drops d,b; reserve e backfills
    assert [row["item_id"] for row in out2.selected] == ["c", "e"]
    assert [row["item_id"] for row in out2.selected][0] == "c"
    assert out2.selected[1]["origin"] == "reserve"
    assert out2.selected[1]["action"] == "backfilled"
    assert out2.underfilled_slots == 1
    assert out2.hard_violations == 0
    assert len({row["item_id"] for row in out2.selected}) == len(out2.selected)
    actions = {(row["item_id"], row["action"], row["reason"]) for row in out2.log}
    assert ("d", "skipped_final", "unavailable") in actions
    assert ("b", "skipped_final", "unavailable") in actions
    assert ("e", "backfilled", "reserve_backfill") in actions

    # complete exhaustion gives a short explicit output, no relaxation
    all_blocked = {
        "r1": {iid: "unavailable" for iid in ["b", "c", "d", "e", "f"]},
        "a": "unavailable",
    }
    out3 = live_rank(
        "r1",
        candidates,
        RecordingScorer({"b": 1, "c": 2, "d": 3}),
        restrictions=restrictions,
        context=AdmissibilityContext(availability=all_blocked),
        top_k=3,
        head_limit=3,
    )
    assert out3.selected == []
    assert out3.underfilled_slots == 3
    assert out3.hard_violations == 0


def test_live_rank_empty_config_reproduces_source_and_no_duplicates():
    candidates = ["a", "b", "c", "d", "e"]
    out = live_rank(
        "q",
        candidates,
        RecordingScorer({k: 0.0 for k in candidates}),
        restrictions=_restrictions(),
        context=None,
        top_k=3,
        head_limit=5,
    )
    assert [r["item_id"] for r in out.selected] == ["a", "b", "c"]
    assert [r["source_rank"] for r in out.selected] == [1, 2, 3]
    assert [r["final_rank"] for r in out.selected] == [1, 2, 3]
    assert len({r["item_id"] for r in out.selected}) == len(out.selected)

    # duplicate inputs rejected; explicit source_rank required for mappings
    with pytest.raises(ValueError, match="duplicate"):
        to_candidates(["a", "a"])
    with pytest.raises(ValueError, match="source_rank"):
        to_candidates([{"item_id": "a"}])


def test_offline_policy_hard_backfill_uses_tail_and_never_duplicates():
    items = [f"i{n:02d}" for n in range(1, 13)]
    candidates = pl.DataFrame(
        {
            "item_id": items,
            "source_rank": list(range(1, 13)),
        }
    )
    restrictions = _restrictions(
        availability_enabled=True, availability_on_missing="exclude"
    )
    pre_avail = {
        "q": {
            "i01": "unavailable",
            "i03": "unavailable",
            **{f"i{n:02d}": "available" for n in range(2, 13) if n != 3},
        }
    }
    ctx = AdmissibilityContext(availability=pre_avail)
    final_avail = {
        "q": {
            **pre_avail["q"],
            "i04": "unavailable",  # selected head item blocked at final check
        }
    }
    out = apply_diversity_policy(
        "q",
        candidates,
        policy="control",
        restrictions=restrictions,
        context=ctx,
        final_context=AdmissibilityContext(availability=final_avail),
        top_k=3,
        head_limit=5,
    )
    # pre head = i02,i04,i05,i06,i07; final drops i04; backfill i06
    assert [r["item_id"] for r in out.selected] == ["i02", "i05", "i06"]
    assert out.selected[2]["origin"] == "reserve"
    assert out.selected[2]["action"] == "backfilled"
    assert len({r["item_id"] for r in out.selected}) == 3
    assert out.underfilled_slots == 0
    assert out.hard_violations == 0

    # complete exhaustion including tail returns short output
    all_blocked = AdmissibilityContext(
        availability={"q": {iid: "unavailable" for iid in items}}
    )
    short = apply_diversity_policy(
        "q",
        candidates,
        policy="control",
        restrictions=restrictions,
        context=all_blocked,
        top_k=3,
        head_limit=5,
    )
    assert short.selected == []
    assert short.underfilled_slots == 3


def test_soft_quota_relaxation_and_missing_class_not_grouped():
    items = ["a", "b", "c", "d", "e", "f", "g", "h"]
    candidates = pl.DataFrame(
        {"item_id": items, "source_rank": list(range(1, len(items) + 1))}
    )
    titles = {iid: "same title" for iid in items}
    classes = {
        "a": "known",
        "b": "known",
        "c": "known",
        "d": "known",
        "e": "",
        "f": "",
        "g": "",
        "h": "other",
    }
    out = apply_diversity_policy(
        "q",
        candidates,
        policy="title_cap",
        restrictions=_restrictions(),
        context=None,
        top_k=5,
        head_limit=8,
        titles=titles,
    )
    # cap=1: chosen a (1), others deferred; need 4 -> backfill b,c,d,e
    assert [r["item_id"] for r in out.selected] == ["a", "b", "c", "d", "e"]
    assert out.relaxed_slots == 4
    assert out.underfilled_slots == 0
    assert sum(r["origin"] == "quota_deferred" for r in out.selected) == 4

    out_class = apply_diversity_policy(
        "q",
        candidates,
        policy="class_cap",
        restrictions=_restrictions(),
        context=None,
        top_k=6,
        head_limit=8,
        classes=classes,
    )
    # known cap=3: a,b,c chosen; d deferred; unknown e,f,g chosen freely; h chosen
    assert [r["item_id"] for r in out_class.selected] == ["a", "b", "c", "e", "f", "g"]
    assert out_class.relaxed_slots == 0
    assert out_class.underfilled_slots == 0
    # missing class items are not capped as one shared group
    assert "d" not in [r["item_id"] for r in out_class.selected]
    assert any(
        row["item_id"] == "d"
        and row["action"] == "skipped"
        and row["reason"] == "quota_class_cap"
        for row in out_class.log
    )


def test_mmr_settings_ties_edges_missing_and_zero_norm():
    candidates = [
        {"item_id": iid, "source_rank": pos}
        for pos, iid in enumerate(["a", "b", "c"], start=1)
    ]
    vectors = {
        "a": np.array([1.0, 0.0]),
        "b": np.array([1.0, 0.0]),
        "c": np.array([0.0, 1.0]),
    }
    l1 = apply_diversity_policy(
        "q",
        candidates,
        policy="mmr",
        restrictions=_restrictions(),
        context=None,
        top_k=3,
        head_limit=3,
        vectors=vectors,
        mmr_lambda=1.0,
    )
    assert [r["item_id"] for r in l1.selected] == ["a", "b", "c"]
    l0 = apply_diversity_policy(
        "q",
        candidates,
        policy="mmr",
        restrictions=_restrictions(),
        context=None,
        top_k=2,
        head_limit=3,
        vectors=vectors,
        mmr_lambda=0.0,
    )
    # first a (tie by position), then c (farther than identical b)
    assert [r["item_id"] for r in l0.selected] == ["a", "c"]
    mixed = apply_diversity_policy(
        "q",
        candidates,
        policy="mmr",
        restrictions=_restrictions(),
        context=None,
        top_k=3,
        head_limit=3,
        vectors=vectors,
        mmr_lambda=0.5,
    )
    # after a: b has similarity 1, c similarity 0 -> c wins despite lower rel
    assert [r["item_id"] for r in mixed.selected] == ["a", "c", "b"]
    same_vectors = {"a": np.array([1.0, 0.0]), "b": np.array([1.0, 0.0]), "c": np.array([1.0, 0.0])}
    tie = apply_diversity_policy(
        "q",
        candidates,
        policy="mmr",
        restrictions=_restrictions(),
        context=None,
        top_k=3,
        head_limit=3,
        vectors=same_vectors,
        mmr_lambda=0.5,
    )
    assert [r["item_id"] for r in tie.selected] == ["a", "b", "c"]
    one = apply_diversity_policy(
        "q",
        candidates[:1],
        policy="mmr",
        restrictions=_restrictions(),
        context=None,
        top_k=3,
        head_limit=3,
        vectors=vectors,
    )
    assert [r["item_id"] for r in one.selected] == ["a"]
    assert one.underfilled_slots == 2
    empty = apply_diversity_policy(
        "q",
        [],
        policy="mmr",
        restrictions=_restrictions(),
        context=None,
        top_k=3,
        head_limit=3,
        vectors=vectors,
    )
    assert empty.selected == [] and empty.underfilled_slots == 3
    with pytest.raises(ValueError, match="missing embedding"):
        apply_diversity_policy(
            "q",
            candidates,
            policy="mmr",
            restrictions=_restrictions(),
            context=None,
            top_k=2,
            head_limit=3,
            vectors={"a": np.array([1.0, 0.0])},
        )
    with pytest.raises(ValueError, match="zero"):
        apply_diversity_policy(
            "q",
            candidates[:1],
            policy="mmr",
            restrictions=_restrictions(),
            context=None,
            top_k=1,
            head_limit=1,
            vectors={"a": np.array([0.0, 0.0])},
        )
    # only head vectors are required; tail items need no vectors
    many = [
        {"item_id": f"m{n}", "source_rank": n} for n in range(1, 26)
    ]
    vec_head = {f"m{n}": np.array([1.0, float(n)]) for n in range(1, 21)}
    out = apply_diversity_policy(
        "q",
        many,
        policy="mmr",
        restrictions=_restrictions(),
        context=None,
        top_k=5,
        head_limit=20,
        vectors=vec_head,
    )
    assert len(out.selected) == 5
    assert all(int(r["item_id"][1:]) <= 20 for r in out.selected)


def test_parse_restrictions_validation():
    r = parse_restrictions(
        {
            "availability": {"enabled": True, "on_missing": "exclude"},
            "forbidden_pairs": {"enabled": False},
            "source_item_exclusion": {"enabled": False},
            "history": {"viewed": {"mode": "cooldown", "window": 5}},
        }
    )
    assert r.availability_enabled and r.history_rules == (("viewed", "cooldown", 5.0),)
    with pytest.raises(ValueError, match="on_missing"):
        parse_restrictions({"availability": {"enabled": True, "on_missing": "?"}})
    with pytest.raises(ValueError, match="mode"):
        parse_restrictions({"history": {"viewed": {"mode": "bad"}}})
    with pytest.raises(ValueError, match="window"):
        parse_restrictions({"history": {"viewed": {"mode": "cooldown"}}})


@pytest.mark.parametrize("as_frame", [False, True])
def test_foreign_request_rejected_before_scoring(as_frame):
    rows = [{"request_id": "foreign", "item_id": "b", "source_rank": 1}]
    candidates = pl.DataFrame(rows) if as_frame else rows
    with pytest.raises(ValueError, match="request_id"):
        live_rank("q", candidates, lambda _: pytest.fail("foreign item"),
                  restrictions=Restrictions(), context=None)
    with pytest.raises(ValueError, match="request_id"):
        apply_diversity_policy("q", candidates, policy="control",
                               restrictions=Restrictions(), context=None)


def test_final_backfill_respects_original_order_and_logs_once():
    ctx = {"availability": dict.fromkeys("abcd", True)}
    opts = dict(restrictions=Restrictions(availability_enabled=True),
                context=ctx, top_k=2, head_limit=4)
    for blocked, expected in [("c", ["d", "a"]), ("abc", ["d"])]:
        final = {"availability": {i: i not in blocked for i in "abcd"}}
        out = live_rank("q", list("abcd"), lambda _: [1, 2, 3, 4], final_context=final, **opts)
        assert [x["item_id"] for x in out.selected] == expected
        assert len({x["item_id"] for x in out.log}) == len(out.log)
        assert out.underfilled_slots == 2 - len(expected)
        if len(expected) == 2:
            assert out.selected[1]["reason"] == "reserve_backfill"


def test_iterator_history_indexed_once():
    history = iter([("u", "b", "viewed", 9)])
    scorer = RecordingScorer({"a": 1, "b": 2})
    out = live_rank("q", ["a", "b"], scorer, top_k=2,
                    restrictions=Restrictions(history_rules=(("viewed", "exclude", None),)),
                    context={"history": history, "user_id": "u", "as_of": 10})
    assert scorer.calls == [[("q", "a")]]
    assert [r["item_id"] for r in out.selected] == ["a"]


@pytest.mark.parametrize("limit,expected,relaxed", [(4, "ad", 0), (3, "ab", 1), (2, "ab", 1)])
def test_final_status_before_soft_quota(limit, expected, relaxed):
    out = apply_diversity_policy(
        "q", list("acbd"), policy="title_cap", titles=dict(a="x", b="x", c="y", d="z"),
        restrictions=Restrictions(availability_enabled=True), top_k=2, head_limit=limit,
        context={"availability": dict.fromkeys("abcd", True)},
        final_context={"availability": dict(a=True, b=True, c=False, d=True)},
    )
    assert [r["item_id"] for r in out.selected] == list(expected)
    assert out.relaxed_slots == relaxed
    assert len({x["item_id"] for x in out.log}) == len(out.log)
    if relaxed:
        assert out.selected[-1]["reason"] == "quota_title_cap"


def test_mmr_negative_cosine_is_not_a_bonus():
    out = apply_diversity_policy(
        "q", ["a", "b", "c"], policy="mmr", top_k=2, head_limit=3,
        restrictions=Restrictions(), context=None, mmr_lambda=0.0,
        vectors={"a": [1, 0], "b": [0, 1], "c": [-1, 0]},
    )
    assert [r["item_id"] for r in out.selected] == ["a", "b"]
