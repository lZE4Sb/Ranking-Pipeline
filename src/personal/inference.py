"""Комплект инференса personal hybrid (этап 14): загрузка без fit и без judgments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from src.compare.reader import sha256_file
from src.data.contracts import ITEM_ID, REQUEST_ID
from src.personal.als import load_snapshot, score_batch
from src.personal.features import (
    PERSONAL_FEATURE_COLUMNS,
    PERSONAL_SCHEMA_VERSION,
    apply_ranker_to_hybrid,
    build_personal_features,
)
from src.personal.pipeline import (
    PERSONAL_CANDIDATE_COLUMNS,
    RANKED_CANDIDATE_COLUMNS,
    _generate_als_chunk,
)
from src.ranking import load_ranker_run
from src.retailrocket.prepare import REQUEST_COLUMNS
from src.retailrocket.sources import build_index


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


@dataclass
class InferenceManifest:
    run_id: str
    tag: str
    cutoff_utc: str
    cutoff_ms: int
    slice_dir: str
    slice_checksums: dict
    als_metadata_sha256: str
    ranker_metadata_sha256: str
    model_sha256: str
    feature_schema_version: str
    feature_names: list[str]
    list_size: int
    test_used: bool = False
    judgments_not_read: bool = True

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "tag": self.tag,
            "cutoff_utc": self.cutoff_utc,
            "cutoff_ms": self.cutoff_ms,
            "slice_dir": self.slice_dir,
            "slice_checksums": self.slice_checksums,
            "als_metadata_sha256": self.als_metadata_sha256,
            "ranker_metadata_sha256": self.ranker_metadata_sha256,
            "model_sha256": self.model_sha256,
            "feature_schema_version": self.feature_schema_version,
            "feature_names": self.feature_names,
            "list_size": self.list_size,
            "test_used": False,
            "judgments_not_read": True,
        }


class PersonalInferencePack:
    """Загруженный ALS + CatBoost ranker + схема personal_v1 для inference."""

    def __init__(self, *, run_dir: Path, tag: str, metadata: dict, slice_meta: dict,
                 als_model, ranker, manifest: InferenceManifest):
        self.run_dir = run_dir
        self.tag = tag
        self.metadata = metadata
        self.slice_meta = slice_meta
        self.als_model = als_model
        self.ranker = ranker
        self.manifest = manifest

    @classmethod
    def load(cls, run_dir: str | Path, *, date: str | None = None,
             tag: str | None = None, split: str = "train") -> "PersonalInferencePack":
        run_dir = Path(run_dir)
        meta_path = run_dir / "metadata.json"
        _require(meta_path.is_file(), f"missing metadata: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        _require(meta.get("format_version") == 2, "inference requires personal format_version=2")
        _require(meta.get("test_used") is False, "inference run test_used must be false")
        _require(meta.get("model_config") is not None, "inference run has no saved model")
        slices = meta.get("slices", {})
        _require(isinstance(slices, dict) and bool(slices), "inference run slices missing")
        if tag is None:
            if date is not None:
                matches = [
                    t for t, e in slices.items()
                    if e.get("cutoff_utc", "").startswith(str(date))
                    and e.get("split") == split
                ]
            else:
                matches = [t for t, e in slices.items() if e.get("split") == split]
            _require(len(matches) == 1, "cannot determine inference slice tag")
            tag = matches[0]
        _require(tag in slices, f"unknown slice tag {tag!r}")
        entry = slices[tag]
        slice_dir = Path(str(entry["slice_dir"]).replace("\\", "/"))
        slice_meta_path = slice_dir / "metadata.json"
        _require(slice_meta_path.is_file(), f"missing slice metadata: {slice_meta_path}")
        slice_meta = json.loads(slice_meta_path.read_text(encoding="utf-8"))
        _require(slice_meta.get("task") == "personal", "slice task must be personal")
        _require(slice_meta.get("test_used") is False, "slice test_used must be false")
        _require(slice_meta.get("split") == entry.get("split"), "slice split mismatch")
        _require(slice_meta.get("debug") is meta.get("debug"), "slice debug mismatch")
        _require(slice_meta.get("cutoff_utc") == entry.get("cutoff_utc")
                 and int(slice_meta.get("cutoff_ms")) == int(entry.get("cutoff_ms")),
                 "slice cutoff mismatch")
        prepare_checks = slice_meta.get("prepare_checksums", {})
        slice_checksums = {}
        for name in ("history_events.parquet", "catalog.parquet", "requests.parquet"):
            path = slice_dir / name
            _require(path.is_file(), f"missing slice artifact {name}")
            actual = sha256_file(path)
            _require(actual == prepare_checks.get(name),
                     f"slice checksum mismatch for {name}")
            slice_checksums[name] = actual
            if name in entry.get("checksums", {}):
                _require(entry["checksums"][name] == actual,
                         f"slice manifest checksum mismatch for {name}")
        personal_config = meta.get("personal_config", {}).get("personal", {})
        list_size = int(personal_config.get("list_size", 100))
        # ALS snapshot проверяет собственные контрольные суммы и словари.
        als_dir = run_dir / tag / "als"
        als_model = load_snapshot(als_dir)
        _require(als_model.metadata.get("cutoff_ms") == int(entry["cutoff_ms"]),
                 "ALS cutoff differs from slice")
        _require(als_model.metadata.get("split") == entry.get("split"),
                 "ALS split differs from slice")
        _require(als_model.metadata.get("slice_checksums") == slice_checksums,
                 "ALS slice checksums differ from slice")
        # Ranker artifact проверяет model/feature_schema/config checksums и схему.
        ranker_dir = run_dir / tag / "ranker"
        ranker = load_ranker_run(ranker_dir)
        _require(ranker.feature_schema_version == PERSONAL_SCHEMA_VERSION,
                 "ranker schema must be personal_v1")
        _require(tuple(ranker.feature_names) == tuple(PERSONAL_FEATURE_COLUMNS),
                 "ranker feature names mismatch with personal_v1")
        feat_meta = meta.get("features", {}).get(tag)
        _require(isinstance(feat_meta, dict), "saved features metadata missing")
        _require(feat_meta.get("schema_version") == PERSONAL_SCHEMA_VERSION
                 and feat_meta.get("feature_names") == list(PERSONAL_FEATURE_COLUMNS),
                 "saved features schema mismatch")
        # Проверяем ключевые артефакты по корневому artifact_checksums, не судя judgments.
        declared = meta.get("artifact_checksums", {})
        for rel in (
            f"{tag}/als/metadata.json",
            f"{tag}/ranker/metadata.json",
            f"{tag}/ranker/model.cbm",
            f"{tag}/ranker/feature_schema.json",
        ):
            expected = declared.get(rel)
            if expected is not None:
                path = run_dir / rel
                _require(path.is_file() and sha256_file(path) == expected,
                         f"artifact checksum mismatch: {rel}")
        manifest = InferenceManifest(
            run_id=str(meta.get("run_id")),
            tag=tag,
            cutoff_utc=str(entry["cutoff_utc"]),
            cutoff_ms=int(entry["cutoff_ms"]),
            slice_dir=str(slice_dir),
            slice_checksums=slice_checksums,
            als_metadata_sha256=sha256_file(als_dir / "metadata.json"),
            ranker_metadata_sha256=sha256_file(ranker_dir / "metadata.json"),
            model_sha256=sha256_file(ranker_dir / "model.cbm"),
            feature_schema_version=PERSONAL_SCHEMA_VERSION,
            feature_names=list(PERSONAL_FEATURE_COLUMNS),
            list_size=list_size,
        )
        return cls(
            run_dir=run_dir, tag=tag, metadata=meta, slice_meta=slice_meta,
            als_model=als_model, ranker=ranker, manifest=manifest,
        )

    def predict_slice(self, *, request_ids: list[str] | None = None,
                      chunk_size: int | None = None) -> pl.DataFrame:
        """Построить hybrid-кандидатов, признаки и ranked-список без judgments и без fit."""
        slice_dir = Path(self.manifest.slice_dir)
        entry = self.metadata["slices"][self.tag]
        requests = pl.read_parquet(slice_dir / "requests.parquet").select(REQUEST_COLUMNS)
        if request_ids is not None:
            wanted = {str(x) for x in request_ids}
            requests = requests.filter(pl.col(REQUEST_ID).is_in(list(wanted)))
        if requests.height:
            requests = requests.sort(REQUEST_ID)
        if requests.height == 0:
            return pl.DataFrame(schema={
                name: dtype for name, dtype in {
                    "task": pl.String, "request_id": pl.String, "source": pl.String,
                    "protocol": pl.String, "item_id": pl.String,
                    "source_score": pl.Float64, "source_rank": pl.Int64,
                    "final_rank": pl.Int64, "origin": pl.String,
                    "backfilled": pl.Boolean, "origin_score": pl.Float64,
                    "origin_rank": pl.Int64, "score_type": pl.String,
                    "fallback_reason": pl.String, "filter_reason": pl.String,
                    "als_dot": pl.Float64, "hybrid_rank": pl.Int64,
                    "ranker_score": pl.Float64,
                }.items()
            })
        history = pl.read_parquet(slice_dir / "history_events.parquet")
        catalog = pl.read_parquet(slice_dir / "catalog.parquet")
        cutoff_ms = int(entry["cutoff_ms"])
        list_size = self.manifest.list_size
        if chunk_size is None:
            chunk_size = int(
                self.metadata.get("personal_config", {}).get("personal", {}).get(
                    "chunk_size", 128
                )
            )
        index = build_index(
            history, requests,
            {"task": "personal", "cutoff_ms": cutoff_ms, "list_size": list_size},
        )
        recents_by_user: dict[str, list[tuple[str, int, int]]] = {}
        if index["recents"].height:
            for user_id, item_id, last_ts, rrank in index["recents"].select(
                ["user_id", "item_id", "last_ts", "recent_rank"]
            ).iter_rows():
                if int(rrank) <= list_size:
                    recents_by_user.setdefault(str(user_id), []).append(
                        (str(item_id), int(last_ts), int(rrank))
                    )
        frames = []
        for start in range(0, requests.height, chunk_size):
            chunk = requests.slice(start, chunk_size)
            scores = score_batch(self.als_model, chunk["user_id"].to_list())
            if not np.isfinite(scores).all():
                raise ValueError("non-finite ALS scores during inference")
            frame = _generate_als_chunk(
                chunk,
                model=self.als_model,
                scores=scores,
                index=index,
                recents_by_user=recents_by_user,
                sources=["hybrid", "novel_als"],
                list_size=list_size,
            )
            if frame.height:
                frames.append(frame.select(PERSONAL_CANDIDATE_COLUMNS))
        candidates = (
            pl.concat(frames, how="vertical").select(PERSONAL_CANDIDATE_COLUMNS)
            if frames else pl.DataFrame(schema={
                "task": pl.String, "request_id": pl.String, "source": pl.String,
                "protocol": pl.String, "item_id": pl.String,
                "source_score": pl.Float64, "source_rank": pl.Int64,
                "final_rank": pl.Int64, "origin": pl.String,
                "backfilled": pl.Boolean, "origin_score": pl.Float64,
                "origin_rank": pl.Int64, "score_type": pl.String,
                "fallback_reason": pl.String, "filter_reason": pl.String,
                "als_dot": pl.Float64,
            })
        )
        features, _ = build_personal_features(
            slice_dir, candidates, cutoff_ms=cutoff_ms
        )
        hybrid = candidates.filter(pl.col("source") == "hybrid")
        ranked, _ = apply_ranker_to_hybrid(self.ranker, features, hybrid)
        if ranked.height:
            ranked = ranked.select(RANKED_CANDIDATE_COLUMNS).sort(
                [REQUEST_ID, "final_rank"]
            )
        return ranked
