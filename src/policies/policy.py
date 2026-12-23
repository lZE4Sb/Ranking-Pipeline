"""Жёсткие ограничения, добор и проверка допустимости (этап 10a/10b)."""

from __future__ import annotations

import bisect
import math
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Mapping, Sequence

import polars as pl

MISSING = object()
HISTORY_MODES = ("allow", "exclude", "cooldown")


def normalize_text(value) -> str:
    if value is None:
        return ""
    return " ".join(
        unicodedata.normalize("NFKC", str(value)).casefold().split()
    )


@dataclass(frozen=True)
class Restrictions:
    availability_enabled: bool = False
    availability_on_missing: str = "exclude"
    forbidden_pairs_enabled: bool = False
    source_item_exclusion_enabled: bool = False
    history_rules: tuple[tuple[str, str, float | None], ...] = ()


def parse_restrictions(cfg) -> Restrictions:
    avail = cfg.get("availability", {}) if cfg is not None else {}
    forbidden = cfg.get("forbidden_pairs", {}) if cfg is not None else {}
    source = cfg.get("source_item_exclusion", {}) if cfg is not None else {}
    history = cfg.get("history", {}) if cfg is not None else {}
    on_missing = avail.get("on_missing", "exclude")
    if on_missing not in ("error", "exclude"):
        raise ValueError("availability.on_missing must be 'error' or 'exclude'")
    rules = []
    for event_type, rule in history.items():
        mode = rule.get("mode", "allow")
        if mode not in HISTORY_MODES:
            raise ValueError(f"unsupported history mode {mode!r} for {event_type!r}")
        window = rule.get("window")
        if mode == "cooldown":
            if type(window) not in (int, float) or not math.isfinite(window) or window < 0:
                raise ValueError(
                    f"cooldown window for {event_type!r} must be finite >= 0"
                )
            window = float(window)
        else:
            window = None
        rules.append((str(event_type), str(mode), window))
    for key, block in (("availability", avail), ("forbidden_pairs", forbidden),
                       ("source_item_exclusion", source)):
        if type(block.get("enabled", False)) is not bool:
            raise TypeError(f"{key}.enabled must be a bool")
    return Restrictions(
        availability_enabled=avail.get("enabled", False),
        availability_on_missing=on_missing,
        forbidden_pairs_enabled=forbidden.get("enabled", False),
        source_item_exclusion_enabled=source.get("enabled", False),
        history_rules=tuple(rules),
    )


@dataclass(frozen=True)
class Admissibility:
    allowed: bool
    reason: str | None


class MissingStatusError(ValueError):
    """Нет обязательного статуса доступности при on_missing=error."""


def _seconds(ts: datetime) -> float:
    # Независимо от локальной временной зоны процесса. Окно для datetime в секундах.
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.timestamp()


class HistoryIndex:
    """Индекс событий (user_id, item_id, event_type) -> отсортированные ts."""

    def __init__(self, events=None):
        self._times: dict[tuple[str, str, str], list[float]] = defaultdict(list)
        if events is None:
            return
        if isinstance(events, pl.DataFrame):
            missing = [
                c
                for c in ("user_id", "item_id", "event_type", "ts")
                if c not in events.columns
            ]
            if missing:
                raise ValueError(f"history events missing columns {missing}")
            rows = events.select(["user_id", "item_id", "event_type", "ts"]).iter_rows()
        else:
            rows = events
        for user_id, item_id, event_type, ts in rows:
            if user_id is None or item_id is None or event_type is None or ts is None:
                raise ValueError("history event contains nulls")
            if isinstance(ts, datetime):
                value = _seconds(ts)
            elif type(ts) in (int, float) and math.isfinite(ts):
                value = float(ts)
            else:
                raise TypeError(f"history ts must be numeric or datetime, got {ts!r}")
            self._times[(str(user_id), str(item_id), str(event_type))].append(value)
        for value in self._times.values():
            value.sort()

    def last_ts_before(
        self, user_id, item_id: str, event_type: str, as_of
    ):
        if user_id is None:
            return None
        key = (str(user_id), str(item_id), str(event_type))
        times = self._times.get(key)
        if not times:
            return None
        if isinstance(as_of, datetime):
            bound = _seconds(as_of)
        elif type(as_of) in (int, float) and math.isfinite(as_of):
            bound = float(as_of)
        else:
            raise TypeError("as_of must be numeric or datetime for history rules")
        idx = bisect.bisect_left(times, bound) - 1
        if idx < 0:
            return None
        return times[idx]


@dataclass
class AdmissibilityContext:
    availability: Mapping | None = None
    prohibited_pairs: set[tuple[str, str]] | None = None
    source_items: Mapping[str, set[str]] | set[str] | None = None
    history: HistoryIndex | object | None = None
    user_id: str | None = None
    as_of: object | None = None


def _context_values(context) -> dict:
    if context is None:
        return {}
    if isinstance(context, AdmissibilityContext):
        return {
            "availability": context.availability,
            "prohibited_pairs": context.prohibited_pairs,
            "source_items": context.source_items,
            "history": context.history,
            "user_id": context.user_id,
            "as_of": context.as_of,
        }
    if isinstance(context, Mapping):
        return dict(context)
    raise TypeError("context must be AdmissibilityContext, mapping or None")


def _prepare_context(context, restrictions):
    values = _context_values(context)
    if restrictions.forbidden_pairs_enabled and values.get("prohibited_pairs") is None:
        raise ValueError("prohibited_pairs required when forbidden_pairs is enabled")
    if restrictions.source_item_exclusion_enabled and values.get("source_items") is None:
        raise ValueError("source_items required when source_item_exclusion is enabled")
    if any(mode != "allow" for _, mode, _ in restrictions.history_rules):
        history = values.get("history")
        if not isinstance(history, HistoryIndex):
            values["history"] = HistoryIndex(history)
    return values


def _status_value(value):
    if value is MISSING or value is None:
        return MISSING
    if isinstance(value, bool):
        return "available" if value else "unavailable"
    if isinstance(value, int) and value in (0, 1):
        return "available" if value == 1 else "unavailable"
    if isinstance(value, str):
        norm = value.strip().casefold()
        if norm in ("available", "allowed", "in_stock", "active", "true", "1", "yes"):
            return "available"
        if norm in (
            "unavailable",
            "blocked",
            "out_of_stock",
            "inactive",
            "false",
            "0",
            "no",
        ):
            return "unavailable"
        if norm in ("unknown", "missing", ""):
            return MISSING
    raise ValueError(f"unsupported availability status {value!r}")


def _lookup_availability(availability, request_id: str, item_id: str):
    if availability is None:
        return MISSING
    if not isinstance(availability, Mapping):
        raise TypeError("availability must be a mapping")
    if request_id in availability and isinstance(availability[request_id], Mapping):
        per_request = availability[request_id]
        if item_id in per_request:
            return per_request[item_id]
    key = (request_id, item_id)
    if key in availability:
        return availability[key]
    if item_id in availability and not isinstance(availability[item_id], Mapping):
        return availability[item_id]
    return MISSING


def check_admissibility(
    request_id: str,
    item_id: str,
    restrictions: Restrictions,
    *,
    availability=None,
    prohibited_pairs=None,
    source_items=None,
    history=None,
    user_id=None,
    as_of=None,
) -> Admissibility:
    """Единая проверка до скоринга и перед возвратом результата."""
    if restrictions.availability_enabled:
        raw = _lookup_availability(availability, request_id, item_id)
        status = _status_value(raw)
        if status is MISSING:
            if restrictions.availability_on_missing == "error":
                raise MissingStatusError(
                    f"missing availability status for {request_id}/{item_id}"
                )
            return Admissibility(False, "unknown_status")
        if status == "unavailable":
            return Admissibility(False, "unavailable")
    if restrictions.forbidden_pairs_enabled:
        if prohibited_pairs and (request_id, item_id) in prohibited_pairs:
            return Admissibility(False, "forbidden_pair")
    if restrictions.source_item_exclusion_enabled:
        if isinstance(source_items, Mapping):
            blocked = item_id in source_items.get(request_id, set())
        else:
            blocked = bool(source_items) and item_id in source_items
        if blocked:
            return Admissibility(False, "source_item")
    active_history = [
        (event_type, mode, window)
        for event_type, mode, window in restrictions.history_rules
        if mode != "allow"
    ]
    if active_history:
        if as_of is None:
            raise ValueError("as_of is required for active history rules")
        index = history if isinstance(history, HistoryIndex) else HistoryIndex(history)
        for event_type, mode, window in active_history:
            last_ts = index.last_ts_before(user_id, item_id, event_type, as_of)
            if last_ts is None:
                continue
            if isinstance(as_of, datetime):
                age = _seconds(as_of) - last_ts
            else:
                age = float(as_of) - last_ts
            if mode == "exclude":
                return Admissibility(False, f"history_{event_type}_exclude")
            if mode == "cooldown" and age < float(window):
                return Admissibility(False, f"history_{event_type}_cooldown")
    return Admissibility(True, None)


def _check_context(request_id: str, item_id: str, restrictions: Restrictions, context) -> Admissibility:
    values = _context_values(context)
    return check_admissibility(
        request_id,
        item_id,
        restrictions,
        availability=values.get("availability"),
        prohibited_pairs=values.get("prohibited_pairs"),
        source_items=values.get("source_items"),
        history=values.get("history"),
        user_id=values.get("user_id"),
        as_of=values.get("as_of"),
    )


@dataclass(frozen=True)
class Candidate:
    item_id: str
    source_rank: int


def to_candidates(candidates, *, request_id: str | None = None) -> list[Candidate]:
    """Привести входной список к Candidate с обязательной исходной позицией."""
    parsed: list[Candidate] = []
    if isinstance(candidates, pl.DataFrame):
        if request_id is not None and "request_id" in candidates.columns:
            if candidates["request_id"].null_count() or (candidates["request_id"] != request_id).any():
                raise ValueError("candidate request_id mismatch")
        if "source_rank" in candidates.columns and not candidates.schema["source_rank"].is_integer():
            raise ValueError("source_rank must be integer")
        missing = [c for c in ("item_id", "source_rank") if c not in candidates.columns]
        if missing:
            raise ValueError(f"candidates missing columns {missing}")
        if candidates["item_id"].null_count() or candidates["source_rank"].null_count():
            raise ValueError("candidates contain nulls")
        for item_id, rank in candidates.select(["item_id", "source_rank"]).iter_rows():
            parsed.append(Candidate(str(item_id), int(rank)))
    else:
        for pos, raw in enumerate(candidates):
            if isinstance(raw, Candidate):
                parsed.append(raw)
            elif isinstance(raw, str):
                parsed.append(Candidate(raw, pos + 1))
            elif isinstance(raw, Mapping):
                if request_id is not None and raw.get("request_id", request_id) != request_id:
                    raise ValueError("candidate request_id mismatch")
                if raw.get("item_id") is None:
                    raise ValueError("candidate mapping must contain item_id")
                if "source_rank" not in raw:
                    raise ValueError("source_rank is required for candidate")
                parsed.append(Candidate(str(raw["item_id"]), raw["source_rank"]))
            else:
                raise TypeError(f"unsupported candidate type {type(raw).__name__}")
    if any(not c.item_id for c in parsed):
        raise ValueError("candidate item_id must be non-empty")
    ranks = [c.source_rank for c in parsed]
    if any(type(r) is not int or r <= 0 for r in ranks) or len(set(ranks)) != len(ranks):
        raise ValueError("source_rank must be unique positive ints")
    if len({c.item_id for c in parsed}) != len(parsed):
        raise ValueError("candidates contain duplicate item_id")
    parsed.sort(key=lambda c: c.source_rank)
    return parsed


@dataclass
class ListOutcome:
    selected: list[dict]
    log: list[dict]
    underfilled_slots: int
    relaxed_slots: int
    hard_violations: int
    head: list[Candidate] = field(default_factory=list)
    reserve: list[Candidate] = field(default_factory=list)


def _log_row(
    request_id: str,
    item_id: str,
    source_rank: int,
    action: str,
    reason: str,
    final_rank: int | None = None,
    origin: str = "source",
) -> dict:
    return {
        "request_id": request_id,
        "item_id": item_id,
        "source_rank": int(source_rank),
        "final_rank": final_rank,
        "origin": origin,
        "action": action,
        "reason": reason,
    }


def _pre_filter(
    request_id: str,
    candidates: Sequence[Candidate],
    restrictions: Restrictions,
    context,
    *,
    head_limit: int,
) -> tuple[list[Candidate], list[Candidate], list[dict]]:
    head: list[Candidate] = []
    reserve: list[Candidate] = []
    logs: list[dict] = []
    for cand in candidates:
        decision = _check_context(request_id, cand.item_id, restrictions, context)
        if not decision.allowed:
            logs.append(
                _log_row(
                    request_id,
                    cand.item_id,
                    cand.source_rank,
                    "skipped_pre",
                    str(decision.reason),
                )
            )
            continue
        if len(head) < head_limit:
            head.append(cand)
        else:
            reserve.append(cand)
    return head, reserve, logs


def _finalize(
    request_id: str,
    selected: list[tuple[Candidate, str, str, str]],
    remaining: Sequence[Candidate],
    restrictions: Restrictions,
    final_context,
    *,
    top_k: int,
    logs: list[dict],
) -> tuple[list[dict], list[dict], int]:
    """Финальная проверка выбранных и добор из резерва того же запроса."""
    final_selected: list[dict] = []
    used_ids: set[str] = set()
    for cand, origin, action, reason in selected:
        if len(final_selected) >= top_k:
            break
        decision = _check_context(request_id, cand.item_id, restrictions, final_context)
        if not decision.allowed:
            logs.append(
                _log_row(
                    request_id,
                    cand.item_id,
                    cand.source_rank,
                    "skipped_final",
                    str(decision.reason),
                    origin=origin,
                )
            )
            continue
        rank = len(final_selected) + 1
        final_selected.append(
            {
                "request_id": request_id,
                "item_id": cand.item_id,
                "source_rank": int(cand.source_rank),
                "final_rank": rank,
                "origin": origin,
                "action": action,
                "reason": reason,
                "backfilled": action == "backfilled",
            }
        )
        logs.append(
            _log_row(
                request_id,
                cand.item_id,
                cand.source_rank,
                action,
                reason,
                final_rank=rank,
                origin=origin,
            )
        )
        used_ids.add(cand.item_id)
    if len(final_selected) < top_k:
        for cand in remaining:
            if len(final_selected) >= top_k:
                break
            if cand.item_id in used_ids:
                continue
            decision = _check_context(request_id, cand.item_id, restrictions, final_context)
            if not decision.allowed:
                logs.append(
                    _log_row(
                        request_id,
                        cand.item_id,
                        cand.source_rank,
                        "skipped_final",
                        str(decision.reason),
                        origin="reserve",
                    )
                )
                continue
            rank = len(final_selected) + 1
            final_selected.append(
                {
                    "request_id": request_id,
                    "item_id": cand.item_id,
                    "source_rank": int(cand.source_rank),
                    "final_rank": rank,
                    "origin": "reserve",
                    "action": "backfilled",
                    "reason": "reserve_backfill",
                    "backfilled": True,
                }
            )
            logs.append(
                _log_row(
                    request_id,
                    cand.item_id,
                    cand.source_rank,
                    "backfilled",
                    "reserve_backfill",
                    final_rank=rank,
                    origin="reserve",
                )
            )
            used_ids.add(cand.item_id)
    violations = sum(
        not _check_context(request_id, row["item_id"], restrictions, final_context).allowed
        for row in final_selected
    )
    return final_selected, logs, violations


def live_rank(
    request_id: str,
    candidates,
    scorer,
    *,
    restrictions: Restrictions,
    context,
    top_k: int = 10,
    head_limit: int | None = None,
    final_context=None,
) -> ListOutcome:
    """Живой вызов: проверка до скоринга, callback только по допустимым парам,
    финальная проверка и добор из резерва того же запроса."""
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive int")
    if head_limit is None:
        head_limit = top_k
    if type(head_limit) is not int or head_limit < top_k:
        raise ValueError("head_limit must be an int >= top_k")
    cands = to_candidates(candidates, request_id=request_id)
    context = _prepare_context(context, restrictions)
    final_ctx = context if final_context is None else _prepare_context(final_context, restrictions)
    head, reserve, logs = _pre_filter(
        request_id, cands, restrictions, context, head_limit=head_limit
    )
    if not head:
        return ListOutcome([], logs, top_k, 0, 0, [], reserve)
    pairs = [(request_id, c.item_id) for c in head]
    raw_scores = scorer(pairs)
    if isinstance(raw_scores, Mapping):
        scores = {}
        for cand in head:
            key_pair = (request_id, cand.item_id)
            if key_pair in raw_scores:
                value = raw_scores[key_pair]
            elif cand.item_id in raw_scores:
                value = raw_scores[cand.item_id]
            else:
                raise ValueError(f"scorer did not return score for {key_pair}")
            scores[cand.item_id] = float(value)
    else:
        values = list(raw_scores)
        if len(values) != len(head):
            raise ValueError("scorer returned wrong number of scores")
        scores = {cand.item_id: float(value) for cand, value in zip(head, values)}
    for value in scores.values():
        if not math.isfinite(value):
            raise ValueError("scorer returned non-finite score")
    ranked = sorted(head, key=lambda c: (-scores[c.item_id], c.source_rank, c.item_id))
    ranked_entries = [(cand, "head", "selected", "selected") for cand in ranked[:top_k]]
    # При выбытии из top-K сохраняем исходный порядок резерва.
    chosen_ids = {c.item_id for c in ranked[:top_k]}
    remaining = [c for c in head if c.item_id not in chosen_ids] + reserve
    selected, logs, violations = _finalize(
        request_id,
        ranked_entries,
        remaining,
        restrictions,
        final_ctx,
        top_k=top_k,
        logs=logs,
    )
    return ListOutcome(
        selected,
        logs,
        top_k - len(selected),
        0,
        violations,
        head,
        reserve,
    )


def _normalized_vectors(vectors, items: Sequence[str]) -> dict[str, "object"]:
    import numpy as np

    out = {}
    for item_id in items:
        if item_id not in vectors:
            raise ValueError(f"missing embedding vector for item {item_id!r}")
        vec = np.asarray(vectors[item_id], dtype=np.float64)
        if vec.ndim != 1 or not np.isfinite(vec).all():
            raise ValueError(f"invalid embedding vector for item {item_id!r}")
        norm = float(np.linalg.norm(vec))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"zero or non-finite embedding norm for item {item_id!r}")
        out[item_id] = vec / norm
    return out


def apply_diversity_policy(
    request_id: str,
    candidates,
    *,
    policy: str,
    restrictions: Restrictions,
    context,
    top_k: int = 10,
    head_limit: int = 20,
    final_context=None,
    titles: Mapping[str, str] | None = None,
    classes: Mapping[str, str] | None = None,
    vectors: Mapping[str, object] | None = None,
    mmr_lambda: float = 0.5,
    max_per_title: int = 1,
    max_per_class: int = 3,
) -> ListOutcome:
    """Аналитическая политика на голове списка (top_k из head_limit)."""
    if policy not in ("control", "title_cap", "class_cap", "mmr"):
        raise ValueError(f"unknown policy {policy!r}")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive int")
    if type(head_limit) is not int or head_limit < top_k:
        raise ValueError("head_limit must be an int >= top_k")
    cands = to_candidates(candidates, request_id=request_id)
    context = _prepare_context(context, restrictions)
    final_ctx = context if final_context is None else _prepare_context(final_context, restrictions)
    head, reserve, logs = _pre_filter(
        request_id, cands, restrictions, context, head_limit=head_limit
    )
    selected_entries: list[tuple[Candidate, str, str, str]] = []
    relaxed_slots = 0

    if policy == "control":
        chosen = head[:top_k]
        selected_entries = [(c, "head", "selected", "selected") for c in chosen]
    elif policy in ("title_cap", "class_cap"):
        cap = max_per_title if policy == "title_cap" else max_per_class
        if type(cap) is not int or cap <= 0:
            raise ValueError("quota must be a positive int")
        groups = titles if policy == "title_cap" else classes
        if groups is None:
            raise ValueError(f"{policy} requires title/class mapping")
        counts: dict[str, int] = defaultdict(int)
        chosen: list[Candidate] = []
        deferred: list[tuple[Candidate, str]] = []
        # Выбывшие товары не занимают квоту. Сначала ищем допустимые
        # альтернативы в голове и только затем ослабляем ограничение.
        for cand in head:
            if len(chosen) == top_k:
                break
            if final_context is not None:
                decision = _check_context(request_id, cand.item_id, restrictions, final_ctx)
                if not decision.allowed:
                    logs.append(_log_row(request_id, cand.item_id, cand.source_rank,
                                         "skipped_final", str(decision.reason), origin="head"))
                    continue
            group = groups.get(cand.item_id, "") or ""
            if group and counts[group] >= cap:
                deferred.append((cand, f"quota_{policy}"))
            else:
                chosen.append(cand)
                if group:
                    counts[group] += 1
        selected_entries = [(c, "head", "selected", "selected") for c in chosen]
        if len(chosen) < top_k:
            need = top_k - len(chosen)
            backfill = deferred[:need]
            deferred = deferred[need:]
            relaxed_slots = len(backfill)
            for cand, reason in backfill:
                selected_entries.append((cand, "quota_deferred", "backfilled", reason))
        for cand, reason in deferred:
            logs.append(
                _log_row(
                    request_id,
                    cand.item_id,
                    cand.source_rank,
                    "skipped",
                    reason,
                )
            )
    else:
        import numpy as np

        if vectors is None:
            raise ValueError("mmr requires vectors")
        if type(mmr_lambda) not in (int, float) or not (0.0 <= float(mmr_lambda) <= 1.0):
            raise ValueError("mmr_lambda must be in [0, 1]")
        lam = float(mmr_lambda)
        if not head:
            selected_entries = []
        else:
            vec_map = _normalized_vectors(vectors, [c.item_id for c in head])
            matrix = np.stack([vec_map[c.item_id] for c in head])
            sims = np.clip(matrix @ matrix.T, 0.0, 1.0)
            length = len(head)
            chosen_idx: list[int] = []
            target = min(top_k, length)
            while len(chosen_idx) < target:
                def _key(i: int):
                    relevance = 1.0 - i / max(1, length - 1)
                    penalty = max((float(sims[i, j]) for j in chosen_idx), default=0.0)
                    value = lam * relevance - (1.0 - lam) * penalty
                    return (-value, i, head[i].item_id)

                nxt = min(
                    (i for i in range(length) if i not in chosen_idx), key=_key
                )
                chosen_idx.append(nxt)
            selected_entries = [
                (head[i], "head", "selected", "selected") for i in chosen_idx
            ]

    # Remaining admissible head items (not in selected) plus tail reserve,
    # in original source order, only for final-stage backfill.
    selected_ids = {c.item_id for c, _, _, _ in selected_entries}
    remaining = sorted(
        [c for c in head if c.item_id not in selected_ids] + reserve,
        key=lambda c: c.source_rank,
    )
    if policy in ("title_cap", "class_cap"):
        # При недоборе голова уже исчерпана, включая отложенные позиции.
        remaining = reserve
    selected, logs, violations = _finalize(
        request_id,
        selected_entries,
        remaining,
        restrictions,
        final_ctx,
        top_k=top_k,
        logs=logs,
    )
    if policy in ("title_cap", "class_cap"):
        # Отдельно учесть ослабления среди добранных из хвоста.
        for row in selected:
            if row["origin"] != "reserve":
                continue
            group = groups.get(row["item_id"], "")
            if group:
                if counts[group] >= cap:
                    relaxed_slots += 1
                    row["reason"] = f"quota_{policy}"
                    for entry in logs:
                        if entry["item_id"] == row["item_id"] and entry["action"] == "backfilled":
                            entry["reason"] = row["reason"]
                counts[group] += 1
    return ListOutcome(
        selected,
        logs,
        top_k - len(selected),
        relaxed_slots,
        violations,
        head,
        reserve,
    )
