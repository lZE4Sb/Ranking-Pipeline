"""Проверенное чтение входов 08/09, каталога и векторов для этапа 10."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from src.data.contracts import ITEM_ID, REQUEST_ID
from src.hybrid import _frame_checksum, _read_json, _sha256_file
from src.policies.policy import normalize_text
from src.rerank.inputs import _reference_hash, load_verified_hybrid_inputs

ALLOWED_SOURCES = ("bm25", "dense", "rrf")


@dataclass
class VerifiedPolicyInputs:
    rerank_dir: Path
    rerank_metadata: dict
    rerank_metadata_stable_sha256: str
    splits: list[str]
    requests: dict[str, pl.DataFrame]
    request_ids: dict[str, list[str]]
    judgments: dict[str, pl.DataFrame]
    titles: dict[str, str]
    classes: dict[str, str]
    catalog_size: int
    missing_class_items: int
    duplicate_title_items: int
    source_lists: dict[tuple[str, str], pl.DataFrame]
    vectors: dict[str, np.ndarray]
    vector_dim: int
    input_checksums: dict[str, str]
    timings: dict
    vectors_info: dict
    catalog_product_class_sha256: str
    raw_fingerprint: str | None
    source_mode: str | None


def parse_source_specs(cfg) -> list[dict]:
    specs = []
    seen: set[str] = set()
    for raw in cfg.policies.sources:
        item = raw
        name = str(item.get("name"))
        kind = str(item.get("kind"))
        source = str(item.get("source"))
        depth = item.get("depth")
        if not name or name in seen:
            raise ValueError("policy source names must be unique non-empty strings")
        seen.add(name)
        if kind not in ("baseline", "reranked"):
            raise ValueError(f"unsupported policy source kind {kind!r}")
        if source not in ALLOWED_SOURCES:
            raise ValueError(f"unsupported policy source {source!r}")
        if kind == "reranked":
            if type(depth) is not int or depth <= 0:
                raise ValueError("reranked policy source requires positive int depth")
        else:
            if depth is not None:
                raise ValueError("baseline policy source must not define depth")
        specs.append(
            {"name": name, "kind": kind, "source": source, "depth": depth}
        )
    if not specs:
        raise ValueError("policies.sources must not be empty")
    return specs


def parse_splits(cfg) -> list[str]:
    splits = [str(s) for s in cfg.policies.get("splits", ["train"])]
    if not splits or any(s not in ("train", "validation") for s in splits):
        raise ValueError("policies.splits may contain only train/validation")
    if len(set(splits)) != len(splits):
        raise ValueError("policies.splits must be unique")
    return splits


def _load_source_table(
    root: Path,
    metadata: dict,
    split: str,
    spec: dict,
    request_ids: set[str],
    catalog_ids: set[str],
):
    kind = spec["kind"]
    filename = (
        f"baseline_full_catalog_{split}.parquet"
        if kind == "baseline"
        else f"reranked_full_catalog_{split}.parquet"
    )
    path = root / filename
    if not path.is_file():
        raise FileNotFoundError(f"missing rerank artifact: {path}")
    expected = metadata.get("artifact_checksums", {}).get(filename)
    if not expected or _sha256_file(path) != expected:
        raise ValueError(f"{filename} checksum mismatch")
    if kind == "baseline":
        columns = ["split", "source", REQUEST_ID, ITEM_ID, "final_rank"]
    else:
        columns = ["split", "source", "depth", REQUEST_ID, ITEM_ID, "final_rank"]
    try:
        frame = pl.read_parquet(path, columns=columns)
    except Exception as exc:
        raise ValueError(f"{filename} missing required columns: {exc}") from exc
    if "label" in pl.read_parquet_schema(path):
        raise ValueError(f"{filename} must not contain labels")
    frame = frame.filter(pl.col("source") == spec["source"])
    if kind == "reranked":
        frame = frame.filter(pl.col("depth") == int(spec["depth"]))
    if frame.height == 0:
        raise ValueError(
            f"{filename} has no rows for source={spec['source']!r}"
            + (f" depth={spec['depth']}" if kind == "reranked" else "")
        )
    if frame["split"].null_count() or (frame["split"] != split).any():
        raise ValueError(f"{filename}: split mismatch")
    if frame[REQUEST_ID].null_count() or frame[ITEM_ID].null_count() or frame["final_rank"].null_count():
        raise ValueError(f"{filename}: null keys or ranks")
    if frame.select([REQUEST_ID, ITEM_ID]).n_unique() != frame.height:
        raise ValueError(f"{filename}: duplicate (request_id, item_id)")
    if set(frame[REQUEST_ID].to_list()) - request_ids:
        raise ValueError(f"{filename}: unknown request ids")
    if set(frame[ITEM_ID].to_list()) - catalog_ids:
        raise ValueError(f"{filename}: unknown item ids")
    frame = frame.rename({"final_rank": "source_rank"}).select(
        [REQUEST_ID, ITEM_ID, "source_rank"]
    )
    if frame.height and int(frame["source_rank"].min()) < 1:
        raise ValueError(f"{filename}: source_rank must be positive")
    for (rid,), group in frame.group_by(REQUEST_ID):
        ranks = sorted(int(x) for x in group["source_rank"].to_list())
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError(f"{filename}: non-contiguous ranks for {rid!r}")
        if len(ranks) > 100:
            raise ValueError(f"{filename}: list longer than 100 for {rid!r}")
    return frame.sort([REQUEST_ID, "source_rank"]), filename, expected


def _load_catalog(cfg, ref, checksums: dict) -> tuple[dict, dict, int, int, str]:
    path = Path(cfg.policies.catalog_path)
    if not path.is_file():
        raise FileNotFoundError(f"catalog parquet not found: {path}")
    schema = pl.read_parquet_schema(path)
    for col in (ITEM_ID, "title", "product_class"):
        if col not in schema:
            raise ValueError(f"catalog missing column {col!r}")
    catalog = pl.read_parquet(path, columns=[ITEM_ID, "title", "product_class"])
    if catalog[ITEM_ID].null_count() or catalog[ITEM_ID].n_unique() != catalog.height:
        raise ValueError("catalog item_id must be unique and non-null")
    if catalog["title"].null_count():
        raise ValueError("catalog title contains nulls")
    expected = ref.catalog.select([ITEM_ID, "title"]).sort(ITEM_ID)
    actual = catalog.select([ITEM_ID, "title"]).sort(ITEM_ID)
    if not actual.equals(expected):
        raise ValueError("catalog IDs/titles differ from verified 08 catalog")
    title_map = {
        str(iid): normalize_text(title)
        for iid, title in catalog.select([ITEM_ID, "title"]).iter_rows()
    }
    class_map = {
        str(iid): normalize_text(cls)
        for iid, cls in catalog.select([ITEM_ID, "product_class"]).iter_rows()
    }
    missing_class = sum(not value for value in class_map.values())
    from collections import Counter

    counts = Counter(title_map.values())
    duplicate_title_items = sum(n for n in counts.values() if n > 1)
    checksums["catalog/catalog.parquet"] = _sha256_file(path)
    product_hash = _frame_checksum(
        catalog.select([ITEM_ID, "title", "product_class"]),
        [ITEM_ID, "title", "product_class"],
    )
    return title_map, class_map, missing_class, duplicate_title_items, product_hash


def _load_vectors(
    ref, catalog_ids: set[str], checksums: dict
) -> tuple[dict[str, np.ndarray], int, dict, dict]:
    timings = {}
    t0 = time.perf_counter()
    prov = ref.metadata.get("vectors_provenance", {}).get("item_vectors")
    if not prov or not prov.get("path") or not prov.get("sha256"):
        raise ValueError("08 metadata missing item vectors provenance")
    path = Path(prov["path"])
    if not path.is_file():
        raise FileNotFoundError(f"item vectors file not found: {path}")
    if _sha256_file(path) != prov["sha256"]:
        raise ValueError("item vectors file checksum mismatch")
    dim = int(prov["dim"])
    vectors_frame = pl.read_parquet(path, columns=[ITEM_ID, "vector"])
    if vectors_frame[ITEM_ID].null_count() or vectors_frame[ITEM_ID].n_unique() != vectors_frame.height:
        raise ValueError("item vectors must have unique non-null item_id")
    if set(vectors_frame[ITEM_ID].to_list()) != catalog_ids:
        raise ValueError("item vector IDs differ from catalog")
    timings["read_sec"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    try:
        matrix = (
            vectors_frame["vector"].list.to_array(dim).to_numpy().astype(np.float64)
        )
    except Exception:
        matrix = np.asarray(vectors_frame["vector"].to_list(), dtype=np.float64)
    if matrix.shape != (vectors_frame.height, dim):
        raise ValueError(
            f"item vectors shape {matrix.shape} != {(vectors_frame.height, dim)}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("item vectors contain non-finite values")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("item vectors have zero or non-finite norms")
    normalized = matrix / norms[:, None]
    vectors = {
        str(item_id): normalized[pos]
        for pos, item_id in enumerate(vectors_frame[ITEM_ID].to_list())
    }
    timings["normalize_sec"] = time.perf_counter() - t1
    timings["total_sec"] = time.perf_counter() - t0
    checksums["hybrid/item_vectors.parquet"] = prov["sha256"]
    info = {
        "path": str(path),
        "sha256": prov["sha256"],
        "dim": dim,
        "n_vectors": int(vectors_frame.height),
        "norm": "l2_normalized_float64",
    }
    return vectors, dim, info, timings


def load_policy_inputs(
    cfg,
    *,
    include_judgments: bool,
    load_vectors: bool = True,
) -> VerifiedPolicyInputs:
    timings = {}
    t0 = time.perf_counter()
    root = Path(cfg.policies.rerank_run)
    meta_path = root / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"rerank metadata not found: {meta_path}")
    metadata = _read_json(meta_path)
    if metadata.get("format_version") != 2:
        raise ValueError("policies require rerank run format_version=2")
    if metadata.get("debug") != bool(cfg.general.debug):
        raise ValueError("rerank debug mode differs from policies debug mode")
    if metadata.get("test_used") is not False:
        raise ValueError("rerank run must have test_used=false")
    split_id = metadata.get("split_id")
    reference = metadata.get("hybrid_reference", {})
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("rerank metadata missing split_id")
    if not reference.get("hybrid_run") or not reference.get("metadata_sha256"):
        raise ValueError("rerank metadata missing hybrid_reference")
    splits = parse_splits(cfg)
    specs = parse_source_specs(cfg)
    checksums: dict[str, str] = {}
    stable_meta = _reference_hash(meta_path, metadata, stable=True)
    checksums["rerank/metadata.json"] = stable_meta
    sources_08 = sorted({spec["source"] for spec in specs})
    depths_08 = sorted(
        {int(spec["depth"]) for spec in specs if spec["kind"] == "reranked"}
    ) or [1]
    ref = load_verified_hybrid_inputs(
        reference["hybrid_run"],
        benchmark_run_dir=None,
        splits=splits,
        sources=sources_08,
        depths=depths_08,
        expected_debug=bool(cfg.general.debug),
        include_judgments=include_judgments,
        stable_metadata=True,
    )
    if ref.hybrid_metadata_sha256 != reference["metadata_sha256"]:
        raise ValueError("08 metadata changed relative to rerank run")
    if ref.metadata.get("split_id") != split_id:
        raise ValueError("08 split_id differs from rerank split_id")
    eval_inputs = metadata.get("evaluation_input_checksums")
    if not isinstance(eval_inputs, dict):
        raise ValueError("rerank metadata missing evaluation_input_checksums")
    for key, value in ref.input_checksums.items():
        if eval_inputs.get(key) != value:
            raise ValueError(f"08 input checksum mismatch for rerank: {key}")
    checksums.update(ref.input_checksums)
    checksums["rerank/08_metadata_sha256"] = reference["metadata_sha256"]

    titles, classes, missing_class, duplicate_titles, product_hash = _load_catalog(
        cfg, ref, checksums
    )
    catalog_ids = set(titles)
    requests = {split: ref.requests[split].sort(REQUEST_ID) for split in splits}
    request_ids = {
        split: sorted(str(x) for x in requests[split][REQUEST_ID].to_list())
        for split in splits
    }
    source_lists: dict[tuple[str, str], pl.DataFrame] = {}
    for split in splits:
        rid_set = set(request_ids[split])
        for spec in specs:
            frame, filename, file_sha = _load_source_table(
                root,
                metadata,
                split,
                spec,
                rid_set,
                catalog_ids,
            )
            source_lists[(split, spec["name"])] = frame
            checksums[f"rerank/{filename}"] = file_sha
    timings["inputs_sec"] = time.perf_counter() - t0

    judgments = dict(ref.judgments) if include_judgments else {}
    vectors: dict[str, np.ndarray] = {}
    vector_dim = 0
    vectors_info: dict = {}
    if load_vectors:
        vectors, vector_dim, vectors_info, vector_timings = _load_vectors(
            ref, catalog_ids, checksums
        )
        timings["vectors_load"] = vector_timings
    return VerifiedPolicyInputs(
        rerank_dir=root,
        rerank_metadata=metadata,
        rerank_metadata_stable_sha256=stable_meta,
        splits=splits,
        requests=requests,
        request_ids=request_ids,
        judgments=judgments,
        titles=titles,
        classes=classes,
        catalog_size=len(catalog_ids),
        missing_class_items=missing_class,
        duplicate_title_items=duplicate_titles,
        source_lists=source_lists,
        vectors=vectors,
        vector_dim=vector_dim,
        input_checksums=checksums,
        timings=timings,
        vectors_info=vectors_info,
        catalog_product_class_sha256=product_hash,
        raw_fingerprint=ref.metadata.get("raw_fingerprint"),
        source_mode=ref.metadata.get("source_mode"),
    )
