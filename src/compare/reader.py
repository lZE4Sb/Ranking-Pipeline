"""Проверка и чтение сохранённых артефактов personal (формат 2) и WANDS (08/09)."""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from src.metrics import judged_at_k, mrr_at_k, recall_at_k

REQUEST_ID = "request_id"
ITEM_ID = "item_id"
LABEL = "label"
DAY_MS = 86_400_000
TEST_CUTOFF_MS = 1441584000000  # 2015-09-07T00:00:00Z
PERSONAL_TRAIN_DATES = {"2015-08-03", "2015-08-10", "2015-08-17"}
PERSONAL_NOVEL_SOURCES = {"novel_only_pop", "novel_als"}
PERSONAL_SOURCES = {
    "pop",
    "recent_then_pop",
    "novel_only_pop",
    "als",
    "hybrid",
    "novel_als",
    "hybrid_ranked",
}
WANDS_LABELS = {"Irrelevant": 0, "Partial": 1, "Exact": 2}
WANDS_CANDIDATE_COLUMNS = [
    "request_id",
    "item_id",
    "source",
    "source_score",
    "source_rank",
]


class ArtifactError(ValueError):
    """Несовместимый, устаревший или подменённый артефакт."""


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ArtifactError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def frame_checksum(frame: pl.DataFrame, columns: list[str]) -> str:
    ordered = frame.select(columns).sort(columns)
    buffer = io.StringIO()
    ordered.write_csv(buffer)
    return hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()


def personal_protocol(source: str) -> str:
    return "novel" if source in PERSONAL_NOVEL_SOURCES else "main"


def _safe_rel(root: Path, rel: str) -> Path:
    _require(isinstance(rel, str) and rel and ".." not in Path(rel).parts,
             f"unsafe artifact path {rel!r}")
    path = root / rel
    _require(path.resolve().is_relative_to(root.resolve()),
             f"artifact path escapes root: {rel!r}")
    return path


def _verify_declared_files(root: Path, checks: dict, label: str, cache: "InputCache") -> None:
    _require(bool(checks), f"{label}: empty checksum map")
    for rel, expected in checks.items():
        path = _safe_rel(root, rel)
        cache.record_file(root, rel, path)
        _require(path.is_file(), f"{label}: missing {rel}")
        actual = sha256_file(path)
        _require(actual == expected, f"{label}: checksum mismatch for {rel}")


@dataclass
class InputCache:
    timings: dict = field(default_factory=lambda: {"read_check_sec": 0.0, "files_hashed": 0})
    _file_hashes: dict[str, str] = field(default_factory=dict)
    _personal: dict = field(default_factory=dict)
    _wands_hybrid: dict = field(default_factory=dict)
    _wands_rerank: dict = field(default_factory=dict)

    def record_file(self, root: Path, rel: str, path: Path) -> None:
        key = str(path.resolve())
        if key not in self._file_hashes:
            self._file_hashes[key] = sha256_file(path)
            self.timings["files_hashed"] += 1

    def file_sha(self, path: Path) -> str:
        key = str(path.resolve())
        if key not in self._file_hashes:
            self._file_hashes[key] = sha256_file(path)
            self.timings["files_hashed"] += 1
        return self._file_hashes[key]


def stable_metadata_hash(meta: dict) -> str:
    fields = {
        k: v for k, v in meta.items()
        if k not in {"timings", "peak_memory_bytes", "evaluation"}
    }
    payload = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _timed(cache: InputCache, func, *args, **kwargs):
    t0 = time.perf_counter()
    try:
        return func(cache, *args, **kwargs)
    finally:
        cache.timings["read_check_sec"] += time.perf_counter() - t0


@dataclass
class PersonalRun:
    run_dir: Path
    metadata: dict
    slices: dict
    summaries: dict
    metrics: dict
    per_requests: dict
    request_ids: dict
    artifact_bytes: dict
    cache: InputCache
    _judgments: dict = field(default_factory=dict)
    _candidates: dict = field(default_factory=dict)

    def tag_for(self, date: str, split: str = "train") -> str:
        matches = [
            tag
            for tag, entry in self.slices.items()
            if entry["cutoff_utc"][:10] == date and entry["split"] == split
        ]
        _require(len(matches) == 1, f"date {date}/{split} not found in personal run")
        return matches[0]

    def requests(self, date: str, split: str = "train") -> pl.DataFrame:
        _require(date in self.request_ids, f"missing requests for {date}")
        return self.request_ids[date]

    def judgments(self, date: str, split: str = "train") -> pl.DataFrame:
        key = (date, split)
        if key not in self._judgments:
            tag = self.tag_for(date, split)
            slice_dir = Path(self.slices[tag]["slice_dir"])
            self._judgments[key] = pl.read_parquet(slice_dir / "judgments.parquet")
        return self._judgments[key]

    def candidates(self, date: str, source: str, split: str = "train") -> pl.DataFrame:
        tag = self.tag_for(date, split)
        folder = self.run_dir / tag
        if source == "hybrid_ranked":
            path = folder / "ranked_candidates.parquet"
            _require(path.is_file(), f"{tag}: missing ranked_candidates.parquet")
            frame = pl.read_parquet(path, columns=[REQUEST_ID, ITEM_ID, "final_rank"])
        else:
            path = folder / "candidates.parquet"
            _require(path.is_file(), f"{tag}: missing candidates.parquet")
            frame = (
                pl.scan_parquet(path)
                .filter(pl.col("source") == source)
                .select([REQUEST_ID, ITEM_ID, "final_rank"])
                .collect()
            )
        _require(frame.height > 0, f"{tag}/{source}: no candidate rows")
        _require(frame.null_count().to_numpy().sum() == 0,
                 f"{tag}/{source}: null candidate fields")
        _require(frame.select([REQUEST_ID, ITEM_ID]).n_unique() == frame.height,
                 f"{tag}/{source}: duplicate candidate keys")
        _require(frame[ITEM_ID].is_in(
            pl.read_parquet(Path(self.slices[tag]["slice_dir"]) / "catalog.parquet",
                            columns=[ITEM_ID])[ITEM_ID].to_list()).all(),
                 f"{tag}/{source}: candidate outside catalog")
        budget = int(self.metadata["personal_config"]["personal"]["list_size"])
        grouped = frame.group_by(REQUEST_ID).agg(
            pl.len().alias("n"),
            pl.col("final_rank").min().alias("lo"),
            pl.col("final_rank").max().alias("hi"),
            pl.col("final_rank").n_unique().alias("ur"),
            pl.col(ITEM_ID).n_unique().alias("ui"),
        )
        _require(grouped.filter(
            (pl.col("n") > budget) | (pl.col("lo") != 1)
            | (pl.col("hi") != pl.col("n")) | (pl.col("ur") != pl.col("n"))
            | (pl.col("ui") != pl.col("n"))
        ).is_empty(), f"{tag}/{source}: invalid ranks/budget")
        return frame


def load_personal_run(
    run_dir: str | Path,
    *,
    cache: InputCache,
    expected_debug: bool = False,
    expected_budget: int = 100,
) -> PersonalRun:
    key = (str(Path(run_dir).resolve()), expected_debug, expected_budget)
    if key not in cache._personal:
        cache._personal[key] = _timed(
            cache, _load_personal_run, Path(run_dir), expected_debug, expected_budget
        )
    return cache._personal[key]


def _load_personal_run(
    cache: InputCache,
    run_dir: Path,
    expected_debug: bool,
    expected_budget: int,
) -> PersonalRun:
    meta_path = run_dir / "metadata.json"
    _require(meta_path.is_file(), f"missing metadata: {meta_path}")
    metadata = read_json(meta_path)
    _require(metadata.get("format_version") == 2,
             "personal reader requires format_version=2; legacy format 1 is historical")
    _require(metadata.get("test_used") is False, "personal run test_used must be false")
    _require(metadata.get("debug") is expected_debug,
             f"personal debug={metadata.get('debug')} differs from expected {expected_debug}")
    _require(isinstance(metadata.get("evaluation"), dict)
             and metadata.get("evaluation", {}).get("test_used") is False,
             "personal run has no current evaluation block")
    slices = metadata.get("slices")
    _require(isinstance(slices, dict) and bool(slices), "personal slices missing")
    config = metadata.get("personal_config", {}).get("personal", {})
    _require(int(config.get("list_size", -1)) == int(expected_budget),
             "personal budget/list_size mismatch")
    _require(int(config.get("history_days", -1)) == 28, "personal history_days mismatch")
    checks = metadata.get("artifact_checksums")
    _require(isinstance(checks, dict) and bool(checks), "missing artifact_checksums")
    _verify_declared_files(run_dir, checks, "personal artifact_checksums", cache)
    artifact_bytes = {}
    for rel in checks:
        path = run_dir / rel
        if path.is_file():
            artifact_bytes[rel] = path.stat().st_size

    evaluation_reports = metadata["evaluation"].get("reports", {})
    _require(isinstance(evaluation_reports, dict), "evaluation reports missing")
    summaries, metrics_by_tag, per_requests, request_ids = {}, {}, {}, {}
    events_hashes = set()
    for tag, entry in slices.items():
        _require(isinstance(tag, str) and Path(tag).name == tag and tag not in (".", "..", "metadata.json", "config.yaml"),
                 f"invalid slice tag {tag!r}")
        _require(entry.get("split") in ("train", "validation"), f"{tag}: invalid split")
        _require(entry.get("split") == "train", "13a compare allows train slices only")
        cutoff_ms = int(entry.get("cutoff_ms"))
        cutoff_utc = str(entry.get("cutoff_utc"))
        _require(cutoff_ms < TEST_CUTOFF_MS and not cutoff_utc.startswith("2015-09-07"),
                 f"{tag}: test cutoff is closed")
        _require(cutoff_utc[:10] in PERSONAL_TRAIN_DATES,
                 f"{tag}: unsupported personal train date {cutoff_utc}")
        _require(cutoff_ms + 7 * DAY_MS == int(entry.get("horizon_end_ms", -1)),
                 f"{tag}: personal horizon must be 7 days")
        slice_dir = Path(str(entry.get("slice_dir")).replace("\\", "/"))
        slice_meta = read_json(slice_dir / "metadata.json")
        _require(slice_meta.get("task") == "personal", f"{tag}: slice task mismatch")
        _require(slice_meta.get("split") == entry.get("split"), f"{tag}: slice split mismatch")
        _require(slice_meta.get("debug") is expected_debug, f"{tag}: slice debug mismatch")
        _require(slice_meta.get("test_used") is False, f"{tag}: slice test_used must be false")
        _require(int(slice_meta.get("cutoff_ms")) == cutoff_ms
                 and slice_meta.get("cutoff_utc") == cutoff_utc,
                 f"{tag}: slice cutoff mismatch")
        _require(int(slice_meta.get("horizon_end_ms")) == int(entry["horizon_end_ms"]),
                 f"{tag}: slice horizon mismatch")
        _require(int(slice_meta.get("history_start_ms")) == cutoff_ms - 28 * DAY_MS,
                 f"{tag}: slice history window mismatch")
        slip_checks = slice_meta.get("prepare_checksums", {})
        entry_checks = entry.get("checksums", {})
        _require(entry_checks, f"{tag}: slice entry checksums missing")
        _require(entry.get("judgments_sha256") and
                 entry["judgments_sha256"] == slip_checks.get("judgments.parquet"),
                 f"{tag}: judgments_sha256 missing or inconsistent")
        for name in ("history_events.parquet", "catalog.parquet", "requests.parquet",
                     "judgments.parquet"):
            path = slice_dir / name
            _require(path.is_file(), f"{tag}: missing slice file {name}")
            actual = cache.file_sha(path)
            _require(actual == slip_checks.get(name),
                     f"{tag}: slice checksum mismatch for {name}")
            if name in entry_checks:
                _require(actual == entry_checks[name],
                         f"{tag}: slice entry checksum mismatch for {name}")
        events_sha = slice_meta.get("data_identity", {}).get("sha256")
        _require(events_sha and events_sha == entry.get("events_sha256"),
                 f"{tag}: events sha mismatch")
        events_hashes.add(events_sha)

        reports = evaluation_reports.get(tag)
        _require(isinstance(reports, dict), f"{tag}: evaluation report checksums missing")
        _require(set(reports) == {"metrics.json", "summary.json", "per_request.parquet"},
                 f"{tag}: incomplete report checksums")
        for name, expected in reports.items():
            path = run_dir / tag / name
            _require(path.is_file(), f"{tag}: missing report {name}")
            _require(cache.file_sha(path) == expected,
                     f"{tag}: report checksum mismatch for {name}")
        ranked_path = run_dir / tag / "ranked_candidates.parquet"
        apply_info = metadata.get("apply", {}).get(tag, {})
        if ranked_path.is_file():
            _require(apply_info.get("sha256") == cache.file_sha(ranked_path),
                     f"{tag}: ranked_candidates sha256 mismatch with apply metadata")
        elif apply_info.get("sha256"):
            raise ArtifactError(f"{tag}: missing ranked_candidates.parquet")

        summary = read_json(run_dir / tag / "summary.json")
        metrics_json = read_json(run_dir / tag / "metrics.json")
        _require(summary.get("task") == "personal", f"{tag}: summary task mismatch")
        _require(summary.get("test_used") is False, f"{tag}: summary test_used must be false")
        _require(summary.get("cutoff_utc") == cutoff_utc and summary.get("split") == "train",
                 f"{tag}: summary date/split mismatch")
        _require(summary.get("events_sha256") == events_sha,
                 f"{tag}: summary events hash mismatch")
        _require(summary.get("sources") == metrics_json.get("sources"),
                 f"{tag}: summary/metrics sources disagree")
        requests = pl.read_parquet(slice_dir / "requests.parquet", columns=[REQUEST_ID])
        _require(requests[REQUEST_ID].null_count() == 0
                 and requests[REQUEST_ID].n_unique() == requests.height,
                 f"{tag}: invalid slice request ids")
        request_ids[tag] = requests
        per = pl.read_parquet(run_dir / tag / "per_request.parquet")
        _require(set(per.columns) >= {
            "task", "source", "protocol", "metric", "k", "min_label",
            REQUEST_ID, "value", "status",
        }, f"{tag}: per_request columns missing")
        _require(per[REQUEST_ID].null_count() == 0, f"{tag}: null request_id in per_request")
        _require(per.select(["source", "metric", "k", REQUEST_ID]).n_unique() == per.height,
                 f"{tag}: duplicate per_request rows")
        expected_ids = set(requests[REQUEST_ID].to_list())
        summary_sources = summary.get("sources", {})
        _require(bool(summary_sources), f"{tag}: no evaluated sources")
        for source, m in summary_sources.items():
            _require(source in PERSONAL_SOURCES, f"{tag}: unknown source {source}")
            protocol = personal_protocol(source)
            sub = per.filter(pl.col("source") == source)
            _require(sub.height == len(expected_ids) * 3,
                     f"{tag}/{source}: per_request lost requests or has extra rows")
            _require(set(sub[REQUEST_ID].to_list()) == expected_ids,
                     f"{tag}/{source}: per_request request IDs differ")
            _require(set(sub["protocol"].to_list()) == {protocol},
                     f"{tag}/{source}: protocol mismatch")
            _require(set(sub["min_label"].to_list()) == {1},
                     f"{tag}/{source}: min_label mismatch")
            _require(set(sub["metric"].to_list()) == {"recall", "mrr"},
                     f"{tag}/{source}: unexpected metric")
            _require(
                set(zip(sub["metric"].to_list(), sub["k"].to_list()))
                == {("recall", 10), ("recall", 100), ("mrr", 10)},
                f"{tag}/{source}: unexpected metric/k set",
            )
            _require(set(sub["status"].unique().to_list()).issubset(
                {"scored", "no_known_positives"}), f"{tag}/{source}: invalid status")
            scored_values = sub.filter(
                (pl.col("status") == "scored") & pl.col("value").is_not_null()
            )
            _require(scored_values.height == sub.filter(pl.col("status") == "scored").height,
                     f"{tag}/{source}: scored row without value")
            for metric, k, key in (("recall", 10, "recall_10"),
                                   ("recall", 100, "recall_100"),
                                   ("mrr", 10, "mrr_10")):
                rows = sub.filter((pl.col("metric") == metric) & (pl.col("k") == k))
                scored = rows.filter(pl.col("status") == "scored")
                expected_value = float(scored["value"].mean()) if scored.height else None
                actual_value = m.get(key)
                if expected_value is None:
                    _require(actual_value is None, f"{tag}/{source}/{key}: value mismatch")
                else:
                    _require(actual_value is not None
                             and abs(float(actual_value) - expected_value) <= 1e-12,
                             f"{tag}/{source}/{key}: summary/per_request mismatch")
                if metric == "recall":
                    _require(int(m.get(f"n_recall{k}_scored", -1)) == scored.height,
                             f"{tag}/{source}/{key}: denominator mismatch")
                    _require(int(m.get(f"n_recall{k}_total", -1)) == len(expected_ids),
                             f"{tag}/{source}/{key}: total mismatch")
                    exclusions = {}
                    for status in rows["status"].to_list():
                        if status != "scored":
                            exclusions[status] = exclusions.get(status, 0) + 1
                    _require(m.get(f"exclusions_recall{k}") == exclusions,
                             f"{tag}/{source}/{key}: exclusion counts mismatch")
                else:
                    _require(int(m.get("n_mrr", -1)) == scored.height,
                             f"{tag}/{source}: MRR denominator mismatch")
            # Валидация диагностических сумм подгрупп.
            groups = summary.get("subgroups", {}).get(source, {})
            _require(isinstance(groups, dict), f"{tag}/{source}: subgroups missing")
            if "history_1_2" in groups and "history_3plus" in groups:
                for field in ("n_targets", "n_unreachable", "n_scored", "n_hit100"):
                    total = groups["history_1_2"].get(field, 0) + groups["history_3plus"].get(field, 0)
                    _require(total == m.get(field),
                             f"{tag}/{source}: subgroup sum {field} mismatch")
            if protocol == "main" and "repeat_targets" in groups:
                _require(groups["repeat_targets"].get("n_unreachable") == 0,
                         f"{tag}/{source}: repeat targets must be reachable")
            if source == "hybrid":
                _require("groups_nonconstant" in m and "positive_pairs" in m,
                         f"{tag}: hybrid group diagnostics missing")
                _require(0 <= int(m["groups_nonconstant"]) <= int(m["n_hit100"]),
                         f"{tag}: hybrid groups_nonconstant mismatch")
                _require(int(m["positive_pairs"]) >= int(m["groups_nonconstant"]),
                         f"{tag}: hybrid positive_pairs mismatch")
        summaries[tag] = summary
        metrics_by_tag[tag] = metrics_json
        per_requests[tag] = per
    _require(len(events_hashes) == 1, "personal slices use different events files")
    if "model_config" in metadata and metadata["model_config"] is not None:
        _require(isinstance(metadata["model_config"], dict), "model_config invalid")
    return PersonalRun(
        run_dir=run_dir,
        metadata=metadata,
        slices=slices,
        summaries=summaries,
        metrics=metrics_by_tag,
        per_requests=per_requests,
        request_ids=request_ids,
        artifact_bytes=artifact_bytes,
        cache=cache,
    )


@dataclass
class WandsHybridRun:
    run_dir: Path
    metadata: dict
    requests: pl.DataFrame
    judgments: pl.DataFrame
    catalog_ids: set[str]
    summary: dict
    bootstrap: dict
    artifact_bytes: dict
    cache: InputCache
    _predictions: dict = field(default_factory=dict)

    def request_ids(self) -> list[str]:
        return sorted(self.requests[REQUEST_ID].to_list())

    def predictions(self, method: str) -> pl.DataFrame:
        if method in self._predictions:
            return self._predictions[method]
        name = f"{method}_train.parquet"
        path = self.run_dir / name
        _require(path.is_file(), f"missing WANDS predictions {path}")
        frame = pl.read_parquet(path)
        _require(set(frame.columns) >= set(WANDS_CANDIDATE_COLUMNS),
                 f"{name}: columns missing")
        _require(frame.null_count().to_numpy().sum() == 0, f"{name}: nulls")
        _require(set(frame["source"].unique().to_list()) == {method},
                 f"{name}: source mismatch")
        ids = set(self.request_ids())
        _require(set(frame[REQUEST_ID].to_list()).issubset(ids),
                 f"{name}: unknown request ids")
        _require(frame[ITEM_ID].is_in(list(self.catalog_ids)).all(),
                 f"{name}: item outside catalog")
        _require(frame.select([REQUEST_ID, ITEM_ID]).n_unique() == frame.height,
                 f"{name}: duplicate keys")
        grouped = frame.group_by(REQUEST_ID).agg(
            pl.len().alias("n"),
            pl.col("source_rank").min().alias("lo"),
            pl.col("source_rank").max().alias("hi"),
            pl.col("source_rank").n_unique().alias("ur"),
            pl.col(ITEM_ID).n_unique().alias("ui"),
        )
        _require(grouped.filter(
            (pl.col("n") > 100) | (pl.col("lo") != 1)
            | (pl.col("hi") != pl.col("n")) | (pl.col("ur") != pl.col("n"))
            | (pl.col("ui") != pl.col("n"))
        ).is_empty(), f"{name}: invalid ranks/budget")
        out = frame.select(
            REQUEST_ID,
            ITEM_ID,
            (-pl.col("source_rank").cast(pl.Float64)).alias("score"),
            pl.col("source_rank").cast(pl.Int64).alias("rank"),
        )
        self._predictions[method] = out
        return out


def load_wands_hybrid(
    run_dir: str | Path,
    *,
    cache: InputCache,
    expected_debug: bool = False,
    expected_budget: int = 100,
) -> WandsHybridRun:
    key = (str(Path(run_dir).resolve()), expected_debug, expected_budget)
    if key not in cache._wands_hybrid:
        cache._wands_hybrid[key] = _timed(
            cache, _load_wands_hybrid, Path(run_dir), expected_debug, expected_budget
        )
    return cache._wands_hybrid[key]


def _load_wands_hybrid(
    cache: InputCache,
    run_dir: Path,
    expected_debug: bool,
    expected_budget: int,
) -> WandsHybridRun:
    meta_path = run_dir / "metadata.json"
    _require(meta_path.is_file(), f"missing metadata: {meta_path}")
    metadata = read_json(meta_path)
    _require(metadata.get("adapter") == "wands", "WANDS hybrid adapter mismatch")
    _require(metadata.get("task") == "search", "WANDS hybrid task mismatch")
    _require(metadata.get("test_used") is False, "WANDS hybrid test_used must be false")
    _require(metadata.get("debug") is expected_debug,
             "WANDS hybrid debug mismatch")
    _require(metadata.get("source_mode") == "pinned", "WANDS hybrid must use pinned source")
    _require(metadata.get("test_requests_encoded") == 0,
             "WANDS hybrid encoded test requests")
    _require(isinstance(metadata.get("split_id"), str) and metadata["split_id"],
             "WANDS hybrid split_id missing")
    cfg = metadata.get("hybrid_config", {})
    _require(cfg.get("data", {}).get("adapter") == "wands", "hybrid_config adapter mismatch")
    _require(cfg.get("data", {}).get("task") == "search", "hybrid_config task mismatch")
    _require(cfg.get("data", {}).get("labels") == WANDS_LABELS,
             "hybrid_config labels mismatch")
    _require(cfg.get("debug") is expected_debug, "hybrid_config debug mismatch")
    _require(cfg.get("data", {}).get("source_mode", "pinned") == "pinned",
             "hybrid_config source_mode mismatch")
    _require(cfg.get("retrieval", {}).get("name") == "bm25"
             and cfg.get("retrieval", {}).get("method") == "lucene",
             "hybrid_config retrieval mismatch")
    _require(int(cfg.get("retrieval", {}).get("k", -1)) == int(expected_budget),
             "hybrid_config budget mismatch")
    _require(int(cfg.get("metrics", {}).get("min_label", -1)) == 2,
             "hybrid_config min_label mismatch")
    _require({10, 100}.issubset(set(cfg.get("metrics", {}).get("ks", []))),
             "hybrid_config ks mismatch")
    _require(set(cfg.get("metrics", {}).get("protocols", {}).keys()) == {"full_catalog"},
             "hybrid_config protocols mismatch")
    _require(cfg.get("metrics", {}).get("protocols", {}).get("full_catalog")
             == ["recall", "mrr", "judged"], "hybrid_config full_catalog metrics mismatch")
    for name in ("requests_train.parquet", "catalog_texts.parquet",
                 "judgments_train.parquet", "bm25_train.parquet",
                 "dense_train.parquet", "train_summary.json",
                 "train_bootstrap.json", "train_per_request.parquet",
                 "train_table.parquet"):
        _require((run_dir / name).is_file(), f"WANDS hybrid missing {name}")
    try:
        requests = pl.read_parquet(run_dir / "requests_train.parquet")
        catalog = pl.read_parquet(run_dir / "catalog_texts.parquet")
        judgments = pl.read_parquet(run_dir / "judgments_train.parquet")
    except Exception as exc:
        raise ArtifactError(f"cannot read WANDS hybrid artifact: {exc}") from exc
    _require(requests.columns == [REQUEST_ID, "query_text"], "requests columns mismatch")
    _require(requests[REQUEST_ID].n_unique() == requests.height
             and requests.null_count().to_numpy().sum() == 0
             and (requests["query_text"].str.len_chars() > 0).all(),
             "invalid WANDS requests")
    _require(catalog.columns == [ITEM_ID, "title"], "catalog columns mismatch")
    _require(catalog[ITEM_ID].n_unique() == catalog.height
             and catalog.null_count().to_numpy().sum() == 0, "invalid WANDS catalog")
    _require(set(judgments.columns) == {REQUEST_ID, ITEM_ID, LABEL},
             "judgments columns mismatch")
    _require(judgments.select([REQUEST_ID, ITEM_ID]).n_unique() == judgments.height,
             "duplicate judgments")
    _require(judgments.null_count().to_numpy().sum() == 0, "judgments contain nulls")
    _require(set(judgments[LABEL].unique().to_list()).issubset({0, 1, 2}),
             "judgments labels mismatch")
    _require(set(judgments[REQUEST_ID].to_list()).issubset(set(requests[REQUEST_ID].to_list())),
             "judgments contain unknown requests")
    _require(judgments[ITEM_ID].is_in(catalog[ITEM_ID].to_list()).all(),
             "judgments contain item outside catalog")
    checks = metadata.get("checksums", {})
    _require(checks.get("requests_train_sha256")
             == frame_checksum(requests, [REQUEST_ID, "query_text"]),
             "WANDS requests frame checksum mismatch")
    _require(checks.get("catalog_texts_sha256")
             == frame_checksum(catalog, [ITEM_ID, "title"]),
             "WANDS catalog frame checksum mismatch")
    _require(checks.get("judgments_train_sha256")
             == frame_checksum(judgments, [REQUEST_ID, ITEM_ID, LABEL]),
             "WANDS judgments frame checksum mismatch")
    cand_checks = metadata.get("candidate_checksums", {})
    for method in ("bm25", "dense"):
        try:
            frame = pl.read_parquet(run_dir / f"{method}_train.parquet")
        except Exception as exc:
            raise ArtifactError(f"cannot read WANDS {method} predictions: {exc}") from exc
        _require(cand_checks.get(f"{method}_train_sha256")
                 == frame_checksum(frame, WANDS_CANDIDATE_COLUMNS),
                 f"WANDS {method} frame checksum mismatch")
    eval_meta = metadata.get("evaluation", {})
    _require(eval_meta.get("test_used", False) is False, "WANDS evaluation test_used")
    reports = eval_meta.get("report_sha256", {})
    for name in ("train_summary.json", "train_bootstrap.json",
                 "train_per_request.parquet", "train_table.parquet"):
        _require(reports.get(name) == cache.file_sha(run_dir / name),
                 f"WANDS stale report: {name}")
    summary = read_json(run_dir / "train_summary.json")
    _require(summary.get("metadata", {}).get("split_id") == metadata["split_id"],
             "WANDS summary split_id mismatch")
    _require(summary.get("metadata", {}).get("test_used") is False,
             "WANDS summary test_used")
    _require(summary.get("metadata", {}).get("debug") is expected_debug,
             "WANDS summary debug mismatch")
    bootstrap = read_json(run_dir / "train_bootstrap.json")
    artifact_bytes = {
        name: (run_dir / name).stat().st_size
        for name in ("requests_train.parquet", "catalog_texts.parquet",
                     "judgments_train.parquet", "bm25_train.parquet",
                     "dense_train.parquet", "metadata.json",
                     "train_summary.json", "train_bootstrap.json",
                     "train_per_request.parquet", "train_table.parquet")
    }
    run = WandsHybridRun(
        run_dir=run_dir,
        metadata=metadata,
        requests=requests,
        judgments=judgments,
        catalog_ids=set(catalog[ITEM_ID].to_list()),
        summary=summary,
        bootstrap=bootstrap,
        artifact_bytes=artifact_bytes,
        cache=cache,
    )
    # Проверяем читаемость и корректность обоих источников.
    for method in ("bm25", "dense"):
        run.predictions(method)
    return run


@dataclass
class WandsRerankRun:
    run_dir: Path
    hybrid: WandsHybridRun
    metadata: dict
    reranked: pl.DataFrame
    summary: dict
    bootstrap: dict
    artifact_bytes: dict
    cache: InputCache
    _predictions: dict = field(default_factory=dict)

    def predictions(self, source: str, depth: int) -> pl.DataFrame:
        key = (source, depth)
        if key in self._predictions:
            return self._predictions[key]
        frame = self.reranked.filter(
            (pl.col("source") == source) & (pl.col("depth") == depth)
        )
        _require(frame.height > 0, f"rerank predictions missing for {source}/N={depth}")
        frame = frame.select(
            REQUEST_ID,
            ITEM_ID,
            pl.col("final_rank").cast(pl.Int64).alias("rank"),
        ).with_columns((-pl.col("rank").cast(pl.Float64)).alias("score"))
        self._predictions[key] = frame
        return frame


def load_wands_rerank(
    run_dir: str | Path,
    hybrid_run_dir: str | Path,
    *,
    cache: InputCache,
    expected_debug: bool = False,
    expected_budget: int = 100,
    expected_model: str | None = None,
    expected_revision: str | None = None,
) -> WandsRerankRun:
    hybrid = load_wands_hybrid(
        hybrid_run_dir, cache=cache, expected_debug=expected_debug,
        expected_budget=expected_budget,
    )
    key = (str(Path(run_dir).resolve()), str(hybrid.run_dir.resolve()),
           expected_debug, expected_budget, expected_model, expected_revision)
    if key not in cache._wands_rerank:
        cache._wands_rerank[key] = _timed(
            cache, _load_wands_rerank, Path(run_dir), hybrid, expected_debug,
            expected_budget, expected_model, expected_revision,
        )
    return cache._wands_rerank[key]


def _load_wands_rerank(
    cache: InputCache,
    run_dir: Path,
    hybrid: WandsHybridRun,
    expected_debug: bool,
    expected_budget: int,
    expected_model: str | None,
    expected_revision: str | None,
) -> WandsRerankRun:
    meta_path = run_dir / "metadata.json"
    _require(meta_path.is_file(), f"missing metadata: {meta_path}")
    metadata = read_json(meta_path)
    _require(metadata.get("format_version", 0) >= 2, "WANDS rerank format_version must be >=2")
    _require(metadata.get("adapter") == "wands", "WANDS rerank adapter mismatch")
    _require(metadata.get("task") == "search", "WANDS rerank task mismatch")
    _require(metadata.get("test_used") is False, "WANDS rerank test_used must be false")
    _require(metadata.get("debug") is expected_debug, "WANDS rerank debug mismatch")
    _require(metadata.get("split_id") == hybrid.metadata["split_id"],
             "WANDS rerank split_id differs from hybrid run")
    reference = metadata.get("hybrid_reference", {})
    _require(reference.get("run_id") == hybrid.metadata.get("run_id"),
             "WANDS rerank hybrid_reference run_id mismatch")
    _require(reference.get("metadata_sha256") == stable_metadata_hash(hybrid.metadata),
             "WANDS rerank hybrid metadata checksum mismatch")
    ref_dir = Path(str(reference.get("hybrid_run", "")).replace("\\", "/")).resolve()
    _require(ref_dir == hybrid.run_dir.resolve(),
             "WANDS rerank hybrid_run path mismatch")
    benchmark_dir = Path(str(reference.get("benchmark_run", "")).replace("\\", "/")).resolve()
    if reference.get("benchmark_metadata_sha256"):
        benchmark_meta_path = benchmark_dir / "metadata.json"
        _require(benchmark_meta_path.is_file(), "benchmark reference metadata missing")
        _require(stable_metadata_hash(read_json(benchmark_meta_path))
                 == reference["benchmark_metadata_sha256"],
                 "benchmark reference metadata checksum mismatch")
    model = metadata.get("model", {})
    _require(model.get("model") and model.get("revision"), "WANDS rerank model provenance missing")
    if expected_model is not None:
        _require(model.get("model") == expected_model, "WANDS rerank model mismatch")
    if expected_revision is not None:
        _require(model.get("revision") == expected_revision, "WANDS rerank revision mismatch")
    rg = metadata.get("rerank_config", {})
    _require(rg.get("data", {}).get("adapter") == "wands", "rerank_config adapter mismatch")
    _require(rg.get("data", {}).get("task") == "search", "rerank_config task mismatch")
    _require(rg.get("data", {}).get("labels") == WANDS_LABELS, "rerank_config labels mismatch")
    _require(rg.get("debug") is expected_debug, "rerank_config debug mismatch")
    _require(rg.get("data", {}).get("source_mode", "pinned") == "pinned",
             "rerank_config source_mode mismatch")
    _require(int(rg.get("metrics", {}).get("min_label", -1)) == 2,
             "rerank_config min_label mismatch")
    _require("train" in rg.get("rerank", {}).get("splits", ["train"]),
             "rerank_config has no train split")
    _require("validation" not in rg.get("rerank", {}).get("splits", []),
             "rerank_config unexpectedly includes validation")
    # Ссылки на входные файлы проверяем по фактическим SHA-256.
    for key in ("score_input_checksums", "evaluation_input_checksums"):
        checks = metadata.get(key, {})
        _require(isinstance(checks, dict) and bool(checks), f"{key} missing")
        for rel, expected in checks.items():
            if rel.startswith("hybrid/"):
                path = hybrid.run_dir / rel[len("hybrid/"):]
            elif rel.startswith("benchmark/"):
                path = benchmark_dir / rel[len("benchmark/"):]
            else:
                path = Path(rel)
            _require(path.is_file(), f"{key}: missing input {rel}")
            if rel == "benchmark/metadata.json":
                actual = stable_metadata_hash(read_json(path))
            else:
                actual = cache.file_sha(path)
            _require(actual == expected,
                     f"{key}: checksum mismatch for {rel}")
    for key in ("artifact_checksums", "reranked_checksums"):
        checks = metadata.get(key, {})
        _require(isinstance(checks, dict) and bool(checks), f"{key} missing")
        _verify_declared_files(run_dir, checks, f"WANDS rerank {key}", cache)
    eval_meta = metadata.get("evaluation", {})
    _require(eval_meta.get("test_used") is False, "WANDS rerank evaluation test_used")
    reports = eval_meta.get("report_sha256", {})
    for name in ("full_catalog_summary.json", "full_catalog_bootstrap.json",
                 "full_catalog_table.parquet", "full_catalog_per_request.parquet"):
        _require(reports.get(name) == cache.file_sha(run_dir / name),
                 f"WANDS rerank stale report: {name}")
    path = run_dir / "reranked_full_catalog_train.parquet"
    _require(path.is_file(), "missing reranked_full_catalog_train.parquet")
    try:
        reranked = pl.read_parquet(path)
    except Exception as exc:
        raise ArtifactError(f"cannot read WANDS reranked artifact: {exc}") from exc
    _require(set(["protocol", "split", "source", "depth", REQUEST_ID, ITEM_ID,
                  "final_rank"]) .issubset(set(reranked.columns)),
             "reranked columns missing")
    reranked = reranked.filter(
        (pl.col("protocol") == "full_catalog") & (pl.col("split") == "train")
    )
    _require(reranked.height > 0, "reranked train rows missing")
    _require(
        reranked.select([
            "protocol", "split", "source", "depth", REQUEST_ID, ITEM_ID, "final_rank",
        ]).null_count().to_numpy().sum() == 0,
        "reranked key/rank fields contain nulls",
    )
    _require(reranked.select(["source", "depth", REQUEST_ID, ITEM_ID]).n_unique()
             == reranked.height, "reranked duplicate keys")
    _require(set(reranked["source"].unique().to_list()).issubset({"bm25", "dense", "rrf"}),
             "reranked unexpected source")
    _require(reranked[ITEM_ID].is_in(list(hybrid.catalog_ids)).all(),
             "reranked item outside catalog")
    ids = set(hybrid.request_ids())
    _require(set(reranked[REQUEST_ID].to_list()).issubset(ids),
             "reranked unknown request ids")
    grouped = reranked.group_by(["source", "depth", REQUEST_ID]).agg(
        pl.len().alias("n"),
        pl.col("final_rank").min().alias("lo"),
        pl.col("final_rank").max().alias("hi"),
        pl.col("final_rank").n_unique().alias("ur"),
        pl.col(ITEM_ID).n_unique().alias("ui"),
    )
    _require(grouped.filter(
        (pl.col("n") > expected_budget) | (pl.col("lo") != 1)
        | (pl.col("hi") != pl.col("n")) | (pl.col("ur") != pl.col("n"))
        | (pl.col("ui") != pl.col("n"))
    ).is_empty(), "reranked invalid ranks/budget")
    for source in ("dense", "bm25"):
        for depth in sorted(reranked.filter(pl.col("source") == source)["depth"].unique().to_list()):
            part = reranked.filter((pl.col("source") == source) & (pl.col("depth") == depth))
            requested = set(part[REQUEST_ID].to_list())
            if source == "dense":
                _require(requested == ids, "reranked dense must cover every request")
    summary = read_json(run_dir / "full_catalog_summary.json")
    _require(summary.get("metadata", {}).get("split_id") == hybrid.metadata["split_id"],
             "rerank summary split_id mismatch")
    _require(summary.get("metadata", {}).get("test_used") is False,
             "rerank summary test_used")
    _require(summary.get("metadata", {}).get("debug") is expected_debug,
             "rerank summary debug mismatch")
    bootstrap = read_json(run_dir / "full_catalog_bootstrap.json")
    artifact_bytes = {
        name: (run_dir / name).stat().st_size
        for name in ("metadata.json", "reranked_full_catalog_train.parquet",
                     "full_catalog_summary.json", "full_catalog_bootstrap.json",
                     "full_catalog_per_request.parquet", "full_catalog_table.parquet")
    }
    return WandsRerankRun(
        run_dir=run_dir,
        hybrid=hybrid,
        metadata=metadata,
        reranked=reranked,
        summary=summary,
        bootstrap=bootstrap,
        artifact_bytes=artifact_bytes,
        cache=cache,
    )


def wands_chain_metrics(
    request_ids: list[str],
    predictions: pl.DataFrame,
    judgments: pl.DataFrame,
    catalog_size: int,
    *,
    benchmark: str,
    task: str,
    date: str,
    protocol: str,
    chain: str,
    budget: int,
) -> tuple[dict, pl.DataFrame, dict]:
    """Посчитать full_catalog метрики WANDS и вернуть (summary, wide per_request, diag)."""
    ids = sorted(request_ids)
    pred = predictions.select(
        REQUEST_ID, ITEM_ID, pl.col("score").cast(pl.Float64).alias("score")
    )
    judg = judgments.select(REQUEST_ID, ITEM_ID, LABEL)
    rows = []
    per_rows = []
    metrics = {}
    for k in (10, 100):
        res = recall_at_k(ids, pred, judg, k, min_label=2)
        metrics[f"recall_{k}"] = res.value
        metrics[f"n_recall{k}_total"] = res.n_total
        metrics[f"n_recall{k}_scored"] = res.n_scored
        metrics[f"exclusions_recall{k}"] = res.exclusions
        for rid, value, status in res.per_request.select(
            [REQUEST_ID, "value", "status"]
        ).iter_rows():
            per_rows.append({REQUEST_ID: rid, "metric": "recall", "k": k,
                             "value": value, "status": status})
    res_mrr = mrr_at_k(ids, pred, judg, 10, min_label=2)
    metrics["mrr_10"] = res_mrr.value
    metrics["n_mrr_total"] = res_mrr.n_total
    metrics["n_mrr_scored"] = res_mrr.n_scored
    metrics["exclusions_mrr"] = res_mrr.exclusions
    for rid, value, status in res_mrr.per_request.select(
        [REQUEST_ID, "value", "status"]
    ).iter_rows():
        per_rows.append({REQUEST_ID: rid, "metric": "mrr", "k": 10,
                         "value": value, "status": status})
    res_judged = judged_at_k(ids, pred, judg, 10)
    metrics["judged_10"] = res_judged.value
    metrics["n_judged_total"] = res_judged.n_total
    metrics["n_judged_scored"] = res_judged.n_scored
    metrics["exclusions_judged"] = res_judged.exclusions
    for rid, value, status in res_judged.per_request.select(
        [REQUEST_ID, "value", "status"]
    ).iter_rows():
        per_rows.append({REQUEST_ID: rid, "metric": "judged", "k": 10,
                         "value": value, "status": status})
    per_long = pl.DataFrame(per_rows)
    wide = None
    for metric, k, name in (("recall", 10, "recall_10"),
                            ("recall", 100, "recall_100"),
                            ("mrr", 10, "mrr_10"),
                            ("judged", 10, "judged_10")):
        sub = per_long.filter(
            (pl.col("metric") == metric) & (pl.col("k") == k)
        ).select(
            REQUEST_ID,
            pl.col("value").cast(pl.Float64).alias(name),
            pl.col("status").alias(f"status_{name}"),
        ).sort(REQUEST_ID)
        if wide is None:
            wide = sub
        else:
            wide = wide.join(sub, on=REQUEST_ID, how="full", coalesce=True)
    assert wide is not None
    wide = wide.sort(REQUEST_ID)
    pred_counts = pred.group_by(REQUEST_ID).len().rename({"len": "n"})
    req_frame = pl.DataFrame({REQUEST_ID: ids}, schema={REQUEST_ID: pl.String})
    counts = req_frame.join(pred_counts, on=REQUEST_ID, how="left").with_columns(
        pl.col("n").fill_null(0)
    )
    n_empty = int((counts["n"] == 0).sum())
    n_under = int((counts["n"] < budget).sum())
    unique_items = int(pred[ITEM_ID].n_unique())
    diag = {
        "n_requests": len(ids),
        "n_scored": res_mrr.n_scored,
        "n_no_target": len(ids) - res_mrr.n_scored,
        "n_empty_outputs": n_empty,
        "n_underfilled": n_under,
        "unique_items_returned": unique_items,
        "catalog_coverage": unique_items / catalog_size if catalog_size else None,
        "target_share": res_mrr.n_scored / len(ids) if ids else None,
    }
    metrics.update(diag)
    metrics["protocol"] = protocol
    row = {
        "benchmark": benchmark,
        "task": task,
        "date": date,
        "protocol": protocol,
        "chain": chain,
        "status": "ok",
        "n_requests": diag["n_requests"],
        "n_scored": metrics["n_scored"],
        "n_excluded": res_mrr.n_total - res_mrr.n_scored,
        "exclusions_json": json.dumps(
            {"recall": metrics.get("exclusions_recall10"),
             "mrr": res_mrr.exclusions, "judged": res_judged.exclusions},
            ensure_ascii=False, sort_keys=True,
        ),
        "recall_10": metrics.get("recall_10"),
        "recall_100": metrics.get("recall_100"),
        "mrr_10": metrics.get("mrr_10"),
        "judged_10": metrics.get("judged_10"),
        "coverage": diag["catalog_coverage"],
        "n_underfilled": diag["n_underfilled"],
        "n_empty_outputs": diag["n_empty_outputs"],
        "catalog_size": catalog_size,
        "groups_nonconstant": None,
        "positive_pairs": None,
        "target_share": diag["target_share"],
    }
    return row, wide.select(
        REQUEST_ID, "recall_10", "status_recall_10",
        "recall_100", "status_recall_100",
        "mrr_10", "status_mrr_10",
        "judged_10", "status_judged_10",
    ), metrics


def verify_wands_saved_metrics(
    row: dict,
    metrics: dict,
    saved_records: list[dict],
    *,
    method: str,
    depth: int | None = None,
) -> None:
    """Сверить пересчитанные метрики с сохранённой таблицей WANDS."""
    wanted = {
        ("recall", 10): "recall_10",
        ("recall", 100): "recall_100",
        ("mrr", 10): "mrr_10",
        ("judged", 10): "judged_10",
    }
    for (metric, k), key in wanted.items():
        matches = [
            rec for rec in saved_records
            if rec.get("method") == method
            and rec.get("protocol") == "full_catalog"
            and rec.get("metric") == metric
            and int(rec.get("k", -1)) == k
        ]
        _require(len(matches) == 1, f"saved WANDS metric missing/ambiguous: {method}/{metric}@{k}")
        rec = matches[0]
        value = metrics.get(key)
        if rec.get("value") is None:
            _require(value is None, f"saved WANDS metric mismatch {method}/{metric}@{k}")
        else:
            _require(value is not None and abs(float(rec["value"]) - float(value)) <= 1e-12,
                     f"saved WANDS metric mismatch {method}/{metric}@{k}")
        if metric == "recall":
            exp_total = metrics[f"n_recall{k}_total"]
        elif metric == "mrr":
            exp_total = metrics.get("n_mrr_total", metrics["n_recall10_total"])
        else:
            exp_total = metrics.get("n_judged_total", metrics["n_recall10_total"])
        _require(int(rec.get("n_total", -1)) == int(exp_total),
                 f"saved WANDS n_total mismatch {method}/{metric}@{k}")
        if metric in ("recall", "mrr"):
            exp_scored = metrics[f"n_{'recall'+str(k) if metric=='recall' else 'mrr'}_scored"]
            _require(int(rec.get("n_scored", -1)) == int(exp_scored),
                     f"saved WANDS n_scored mismatch {method}/{metric}@{k}")
        else:
            _require(int(rec.get("n_scored", -1)) == int(metrics["n_judged_scored"]),
                     f"saved WANDS judged n_scored mismatch")
        rec_excl = rec.get("exclusions", {})
        if metric == "recall":
            exp_excl = metrics[f"exclusions_recall{k}"]
        elif metric == "mrr":
            exp_excl = metrics["exclusions_mrr"]
        else:
            exp_excl = metrics["exclusions_judged"]
        _require(rec_excl == exp_excl,
                 f"saved WANDS exclusions mismatch {method}/{metric}@{k}")
