"""Подготовка временных срезов RetailRocket для задач A (personal) и C (item)."""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from pathlib import Path

import polars as pl

from src.data.contracts import ITEM_ID, REQUEST_ID, validate_judgments
from src.retailrocket.io import (
    DAY_MS,
    HOUR_MS,
    TARGET_LABEL,
    TEST_CUTOFF_UTC,
    TRAIN_CUTOFFS_UTC,
    VALIDATION_CUTOFF_UTC,
    TYPE_TO_RAW,
    cutoff_ms,
    iso_utc,
    load_events_slice,
    parse_cutoff,
)

REQUEST_COLUMNS = [
    "request_id",
    "task",
    "user_id",
    "as_of",
    "snapshot_ts",
    "anchor_item_id",
]
REQUEST_SCHEMA = {
    "request_id": pl.String,
    "task": pl.String,
    "user_id": pl.String,
    "as_of": pl.Int64,
    "snapshot_ts": pl.Int64,
    "anchor_item_id": pl.String,
}
JUDGMENT_SCHEMA = {
    "request_id": pl.String,
    "item_id": pl.String,
    "label": pl.Int64,
    "is_novel": pl.Boolean,
}


def task_parameters(cfg) -> dict:
    r = cfg.retailrocket
    cutoff = parse_cutoff(str(r.cutoff_utc))
    T = cutoff_ms(cutoff)
    history_days = int(r.history_days)
    task = str(r.task)
    params = {
        "task": task,
        "split": str(r.split),
        "cutoff_utc": iso_utc(T),
        "cutoff_ms": T,
        "history_days": history_days,
        "history_start_ms": T - history_days * DAY_MS,
        "list_size": int(r.list_size),
        "chunk_size": int(r.chunk_size),
        "seed": int(cfg.general.seed),
        "debug": bool(cfg.general.debug),
    }
    if task == "personal":
        params.update(
            {
                "active_days": int(r.active_days),
                "target_days": int(r.target_days),
                "active_start_ms": T - int(r.active_days) * DAY_MS,
                "horizon_end_ms": T + int(r.target_days) * DAY_MS,
            }
        )
    else:
        params.update(
            {
                "request_hours": int(r.request_hours),
                "target_hours": int(r.target_hours),
                "request_window_end_ms": T + int(r.request_hours) * HOUR_MS,
                "horizon_end_ms": T
                + (int(r.request_hours) + int(r.target_hours)) * HOUR_MS,
                "coview_max_previous": int(r.coview_max_previous),
                "coview_window_ms": int(r.coview_window_ms),
            }
        )
    # Проверяем весь полуоткрытый интервал, включая окно запросов C.
    end = params["horizon_end_ms"]
    if end > cutoff_ms(TEST_CUTOFF_UTC):
        raise ValueError("target horizon overlaps test")
    if params["split"] == "train":
        if end > cutoff_ms(VALIDATION_CUTOFF_UTC):
            raise ValueError("training horizon overlaps validation")
        if r.data.source_mode == "pinned" and cutoff not in TRAIN_CUTOFFS_UTC:
            raise ValueError("unexpected pinned train cutoff")
    elif params["split"] == "validation":
        if r.data.source_mode == "pinned" and cutoff != VALIDATION_CUTOFF_UTC:
            raise ValueError("unexpected pinned validation cutoff")
    else:
        raise ValueError("expected train or validation")
    return params


def debug_selected_ids(seed: int, request_ids: list[str]) -> list[str]:
    """Стабильные 10% целых запросов через SHA-256 от seed и request_id."""
    selected = []
    for rid in request_ids:
        digest = hashlib.sha256(f"{seed}:{rid}".encode("utf-8")).hexdigest()
        if int(digest[:16], 16) % 10 == 0:
            selected.append(rid)
    return selected


def _history_unique_event_counts(history: pl.DataFrame) -> dict:
    counts = {str(TYPE_TO_RAW[t]): 0 for t in ("viewed", "addtocart", "purchased")}
    if history.height:
        for event_type, n in history.group_by("event_type").len().iter_rows():
            counts[str(TYPE_TO_RAW[event_type])] = int(n)
    return counts


def _build_personal(history: pl.DataFrame, future: pl.DataFrame, params: dict):
    T = params["cutoff_ms"]
    active = (
        history.filter(
            (pl.col("ts") >= params["active_start_ms"]) & (pl.col("ts") < T)
        )
        .select("user_id")
        .unique()
        .sort("user_id")
    )
    active_users = active["user_id"].to_list()
    requests = pl.DataFrame(
        [
            {
                "request_id": f"personal:{T}:{user}",
                "task": "personal",
                "user_id": user,
                "as_of": T,
                "snapshot_ts": T,
                "anchor_item_id": None,
            }
            for user in active_users
        ],
        schema=REQUEST_SCHEMA,
        orient="row",
    )
    history_ui = (
        history.group_by(["user_id", "item_id"])
        .agg(pl.col("ts").max().alias("last_ts"))
        .sort(["user_id", "item_id"])
    )
    active_history_ui = (
        history_ui.join(active, on="user_id", how="semi")
        if history_ui.height
        else history_ui
    )
    counts_ui = active_history_ui.group_by("user_id").len().rename({"len": "n_items"})
    short_users = int(counts_ui.filter(pl.col("n_items") <= 2).height)
    longer_users = len(active_users) - short_users

    target_end = params["horizon_end_ms"]
    raw_targets = (
        future.filter(
            (pl.col("ts") >= T)
            & (pl.col("ts") < target_end)
            & pl.col("event_type").is_in(["viewed", "addtocart", "purchased"])
        )
        .with_columns(
            pl.when(pl.col("event_type") == "viewed")
            .then(pl.lit(TARGET_LABEL["viewed"], dtype=pl.Int64))
            .when(pl.col("event_type") == "addtocart")
            .then(pl.lit(TARGET_LABEL["addtocart"], dtype=pl.Int64))
            .otherwise(pl.lit(TARGET_LABEL["purchased"], dtype=pl.Int64))
            .alias("label")
        )
        .group_by(["user_id", "item_id"])
        .agg(pl.col("label").max().alias("label"))
    )
    if raw_targets.height:
        raw_targets = raw_targets.join(active, on="user_id", how="semi")
    targets = raw_targets.join(
        requests.select(["request_id", "user_id"]), on="user_id", how="inner"
    )
    history_pairs = history_ui.select(["user_id", "item_id"]).with_columns(
        pl.lit(True).alias("in_history")
    )
    targets = (
        targets.join(history_pairs, on=["user_id", "item_id"], how="left")
        .with_columns(pl.col("in_history").fill_null(False))
        .with_columns((~pl.col("in_history")).alias("is_novel"))
        .select(["request_id", "item_id", "label", "is_novel"])
        .sort(["request_id", "item_id"])
    )
    judgments = targets
    validate_judgments(
        judgments, requests, allowed_labels=[1, 2, 3], catalog=None
    )
    label_counts = {str(i): 0 for i in (1, 2, 3)}
    if judgments.height:
        for label, n in judgments.group_by("label").len().iter_rows():
            label_counts[str(int(label))] = int(n)
    repeat_pairs = int(judgments.filter(~pl.col("is_novel")).height) if judgments.height else 0
    novel_pairs = int(judgments.filter(pl.col("is_novel")).height) if judgments.height else 0
    users_with_targets = (
        int(judgments["request_id"].n_unique()) if judgments.height else 0
    )
    req_stats = (
        judgments.group_by("request_id")
        .agg(
            pl.col("is_novel").sum().alias("novel_count"),
            pl.len().alias("goal_count"),
        )
        if judgments.height
        else pl.DataFrame(
            schema={
                "request_id": pl.String,
                "novel_count": pl.Int64,
                "goal_count": pl.Int64,
            }
        )
    )
    all_targets_repeat = int(
        req_stats.filter(pl.col("novel_count") == 0).height
    ) if req_stats.height else 0
    users_with_novel = int(req_stats.filter(pl.col("novel_count") > 0).height) if req_stats.height else 0

    catalog = (
        history.select(ITEM_ID).unique().sort(ITEM_ID)
        if history.height
        else pl.DataFrame(schema={ITEM_ID: pl.String})
    )
    diagnostic = {
        "history_unique_events": _history_unique_event_counts(history),
        "catalog": int(catalog.height),
        "users_28d": int(history["user_id"].n_unique()) if history.height else 0,
        "distinct_viewed_items": int(
            history.filter(pl.col("event_type") == "viewed")[ITEM_ID].n_unique()
        )
        if history.height
        else 0,
        "personal": {
            "short_users_1_or_2_items": short_users,
            "users_3plus_items": longer_users,
            "active_users": len(active_users),
            "positive_pairs_by_label": label_counts,
            "repeat_pairs": repeat_pairs,
            "novel_pairs": novel_pairs,
            "all_targets_repeat": all_targets_repeat,
            "users_with_targets": users_with_targets,
            "users_with_novel_targets": users_with_novel,
            "excluded_queries_novel_protocol": all_targets_repeat,
        },
    }
    return catalog, requests, judgments, diagnostic


def _build_item(history: pl.DataFrame, future: pl.DataFrame, params: dict):
    T = params["cutoff_ms"]
    target_hours_ms = params["target_hours"] * HOUR_MS
    request_end = params["request_window_end_ms"]
    end = params["horizon_end_ms"]
    catalog = (
        history.select(ITEM_ID).unique().sort(ITEM_ID)
        if history.height
        else pl.DataFrame(schema={ITEM_ID: pl.String})
    )
    catalog_set = set(catalog[ITEM_ID].to_list())
    history_users = set(history["user_id"].unique().to_list()) if history.height else set()
    views_future = (
        future.filter(
            (pl.col("event_type") == "viewed")
            & (pl.col("ts") >= T)
            & (pl.col("ts") < end)
        )
        .select(["user_id", "ts", "item_id"])
        .sort(["user_id", "ts", "item_id"])
    )
    # Для C предмет цели может уже встречаться у пользователя до T.
    # Проверяем только пары из целевого окна, а не все пары каталога.
    seen_pairs = set(
        history.select(["user_id", "item_id"])
        .join(views_future.select(["user_id", "item_id"]), on=["user_id", "item_id"], how="semi")
        .iter_rows()
    )
    timelines: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for user_id, ts, item_id in views_future.iter_rows():
        timelines[user_id].append((int(ts), str(item_id)))
    requests_rows = []
    judgments_rows = []
    for user_id in sorted(timelines):
        timeline = timelines[user_id]
        if not timeline:
            continue
        first_t = timeline[0][0]
        if not (T <= first_t < request_end):
            continue
        anchors = sorted({item for ts, item in timeline if ts == first_t})
        for anchor in anchors:
            rid = f"item:{T}:{first_t}:{user_id}:{anchor}"
            requests_rows.append(
                {
                    "request_id": rid,
                    "task": "item",
                    "user_id": user_id,
                    "as_of": first_t,
                    "snapshot_ts": T,
                    "anchor_item_id": anchor,
                }
            )
            target_time = None
            goals = set()
            for ts, item in timeline:
                if ts <= first_t or item == anchor:
                    continue
                if ts >= first_t + target_hours_ms or (
                    target_time is not None and ts > target_time
                ):
                    break
                target_time = ts
                goals.add(item)
            for item in sorted(goals):
                judgments_rows.append(
                    {
                        "request_id": rid,
                        "item_id": item,
                        "label": 1,
                        "is_novel": (user_id, item) not in seen_pairs,
                    }
                )
    requests = (
        pl.DataFrame(requests_rows, schema=REQUEST_SCHEMA, orient="row").sort(
            "request_id"
        )
        if requests_rows
        else pl.DataFrame(schema=REQUEST_SCHEMA)
    )
    judgments = (
        pl.DataFrame(judgments_rows, schema=JUDGMENT_SCHEMA, orient="row").sort(
            ["request_id", "item_id"]
        )
        if judgments_rows
        else pl.DataFrame(schema=JUDGMENT_SCHEMA)
    )
    validate_judgments(judgments, requests, allowed_labels=[1], catalog=None)
    no_history = 0
    unseen_anchor = 0
    multi_target = 0
    goals_by_request: dict[str, int] = defaultdict(int)
    for rid in judgments["request_id"].to_list():
        goals_by_request[rid] += 1
    for user_id, anchor, rid in requests.select(
        ["user_id", "anchor_item_id", "request_id"]
    ).iter_rows():
        if user_id not in history_users:
            no_history += 1
        if anchor not in catalog_set:
            unseen_anchor += 1
        if goals_by_request.get(rid, 0) > 1:
            multi_target += 1
    diagnostic = {
        "history_unique_events": _history_unique_event_counts(history),
        "catalog": int(catalog.height),
        "users_28d": int(history["user_id"].n_unique()) if history.height else 0,
        "distinct_viewed_items": int(
            history.filter(pl.col("event_type") == "viewed")[ITEM_ID].n_unique()
        )
        if history.height
        else 0,
        "item": {
            "requests": int(requests.height),
            "requests_with_target": int(judgments["request_id"].n_unique())
            if judgments.height
            else 0,
            "positive_pairs": int(judgments.height),
            "no_history_at_snapshot": no_history,
            "unseen_anchors": unseen_anchor,
            "multi_target": multi_target,
        },
    }
    return catalog, requests, judgments, diagnostic


def prepare_windows(cfg, root: Path) -> dict:
    """Построить H-срез, каталог, запросы и цели для одного T."""
    t0 = time.perf_counter()
    root.mkdir(parents=True, exist_ok=True)
    params = task_parameters(cfg)
    r = cfg.retailrocket
    data = r.data
    source_mode = str(data.source_mode)
    pinned_sha = data.get("pinned_sha256")
    local_identity = data.get("local_identity")
    events, events_meta = load_events_slice(
        data.raw_path,
        start_ms=params["history_start_ms"],
        end_ms=params["horizon_end_ms"],
        source_mode=source_mode,
        pinned_sha256=pinned_sha,
        local_identity=local_identity,
    )
    T = params["cutoff_ms"]
    history = (
        events.filter(pl.col("ts") < T)
        .select(["user_id", "item_id", "event_type", "ts"])
        .sort(["user_id", "ts", "item_id", "event_type"])
    )
    future = (
        events.filter(pl.col("ts") >= T)
        .select(["user_id", "item_id", "event_type", "ts"])
        .sort(["user_id", "ts", "item_id", "event_type"])
    )
    if params["task"] == "personal":
        catalog, requests, judgments, diagnostic = _build_personal(
            history, future, params
        )
    else:
        catalog, requests, judgments, diagnostic = _build_item(
            history, future, params
        )
    full_request_count = int(requests.height)
    full_judgment_count = int(judgments.height)
    debug_info = {"debug": params["debug"]}
    if params["debug"]:
        selected = debug_selected_ids(params["seed"], requests["request_id"].to_list())
        requests = requests.filter(pl.col("request_id").is_in(selected))
        judgments = judgments.filter(pl.col("request_id").is_in(selected))
        debug_info.update(
            {
                "selection": "sha256(seed:request_id)[:16] % 10 == 0",
                "selected_requests": int(requests.height),
                "selected_judgments": int(judgments.height),
                "full_requests": full_request_count,
                "full_judgments": full_judgment_count,
            }
        )
        # Диагностика в debug относится к сохранённым запросам. Индекс и
        # глобальные счётчики истории остаются рассчитанными на всей H.
        selected_users = requests.select("user_id").unique()
        if params["task"] == "personal":
            hist_users = (
                history.join(selected_users, on="user_id", how="semi")
                .group_by("user_id").agg(pl.col("item_id").n_unique().alias("n"))
            )
            short = hist_users.filter(pl.col("n") <= 2).height
            n_goal = judgments["request_id"].n_unique()
            n_new = judgments.filter(pl.col("is_novel"))["request_id"].n_unique()
            novel = int(judgments["is_novel"].sum())
            diagnostic["personal"].update(
                short_users_1_or_2_items=short, users_3plus_items=requests.height - short,
                active_users=requests.height, repeat_pairs=judgments.height - novel, novel_pairs=novel,
                positive_pairs_by_label={str(k): int((judgments["label"] == k).sum()) for k in (1, 2, 3)},
                users_with_targets=n_goal, users_with_novel_targets=n_new,
                all_targets_repeat=n_goal - n_new, excluded_queries_novel_protocol=n_goal - n_new,
            )
        else:
            diagnostic["item"].update(
                requests=requests.height, requests_with_target=judgments["request_id"].n_unique(),
                positive_pairs=judgments.height,
                no_history_at_snapshot=requests.join(history.select("user_id"), on="user_id", how="anti").height,
                unseen_anchors=requests.join(catalog, left_on="anchor_item_id", right_on="item_id", how="anti").height,
                multi_target=judgments.group_by("request_id").len().filter(pl.col("len") > 1).height,
            )
        if judgments.height:
            if params["task"] == "personal":
                validate_judgments(
                    judgments, requests, allowed_labels=[1, 2, 3], catalog=None
                )
            else:
                validate_judgments(
                    judgments, requests, allowed_labels=[1], catalog=None
                )

    # Сохранение артефактов среза.
    history.write_parquet(root / "history_events.parquet")
    catalog.write_parquet(root / "catalog.parquet")
    requests.select(REQUEST_COLUMNS).write_parquet(root / "requests.parquet")
    judgments.select(["request_id", "item_id", "label", "is_novel"]).write_parquet(
        root / "judgments.parquet"
    )
    metadata = {
        "task": params["task"],
        "split": params["split"],
        "cutoff_utc": params["cutoff_utc"],
        "cutoff_ms": T,
        "history_start_ms": params["history_start_ms"],
        "horizon_end_ms": params["horizon_end_ms"],
        "parameters": params,
        "task_parameters": {
            k: params[k]
            for k in (
                "active_days",
                "target_days",
                "request_hours",
                "target_hours",
                "coview_max_previous",
                "coview_window_ms",
            )
            if k in params
        },
        "data_identity": events_meta["data_identity"],
        "events_meta": events_meta,
        "counts": {
            "history_events": int(history.height),
            "catalog": int(catalog.height),
            "requests": int(requests.height),
            "judgments": int(judgments.height),
            "full_requests_before_debug": full_request_count,
            "full_judgments_before_debug": full_judgment_count,
        },
        "diagnostics": diagnostic,
        "debug_info": debug_info,
        "availability_enabled": False,
        "timings": {"prepare_sec": time.perf_counter() - t0},
    }
    return metadata
