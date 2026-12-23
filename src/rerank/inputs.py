"""Чтение и проверка сохранённых выдач этапа 08 для rerank-эксперимента 09."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.hybrid import _frame_checksum, _read_json, _sha256_file
from src.retrieval.common import CANDIDATE_COLUMNS
from src.retrieval.fusion import FUSED_COLUMNS

ALLOWED_SOURCES = ("bm25", "dense", "rrf")
ALLOWED_SPLITS = ("train", "validation")


@dataclass
class VerifiedHybridInputs:
    hybrid_dir: Path
    metadata: dict
    hybrid_metadata_sha256: str
    requests: dict[str, pl.DataFrame]
    query_maps: dict[str, dict[str, str]]
    catalog: pl.DataFrame
    title_map: dict[str, str]
    lists: dict[tuple[str, str], pl.DataFrame]
    judged_pool_lists: dict[str, pl.DataFrame]
    judged_pool_enabled: bool
    benchmark_metadata: dict | None
    input_checksums: dict[str, str]
    judgments: dict[str, pl.DataFrame] = field(default_factory=dict)


def _load_hybrid_requests(
    root: Path,
    metadata: dict,
    split: str,
    checksums: dict[str, str],
) -> pl.DataFrame:
    path = root / f"requests_{split}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"missing hybrid requests: {path}")
    frame = pl.read_parquet(path)
    expected = metadata.get("checksums", {}).get(f"requests_{split}_sha256")
    if not expected or _frame_checksum(frame, [REQUEST_ID, "query_text"]) != expected:
        raise ValueError(f"requests_{split}.parquet checksum mismatch")
    if frame[REQUEST_ID].null_count() or frame["query_text"].null_count():
        raise ValueError(f"requests_{split} contains nulls")
    if frame[REQUEST_ID].n_unique() != frame.height:
        raise ValueError(f"requests_{split} request_id must be unique")
    checksums[f"hybrid/requests_{split}.parquet"] = _sha256_file(path)
    return frame.select([REQUEST_ID, "query_text"]).sort(REQUEST_ID)


def _load_hybrid_catalog(root: Path, metadata: dict, checksums: dict[str, str]) -> pl.DataFrame:
    path = root / "catalog_texts.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"missing hybrid catalog: {path}")
    frame = pl.read_parquet(path)
    expected = metadata.get("checksums", {}).get("catalog_texts_sha256")
    if not expected or _frame_checksum(frame, [ITEM_ID, "title"]) != expected:
        raise ValueError("catalog_texts.parquet checksum mismatch")
    if frame[ITEM_ID].null_count() or frame["title"].null_count():
        raise ValueError("catalog_texts contains nulls")
    if frame[ITEM_ID].n_unique() != frame.height:
        raise ValueError("catalog_texts item_id must be unique")
    checksums["hybrid/catalog_texts.parquet"] = _sha256_file(path)
    return frame.select([ITEM_ID, "title"]).sort(ITEM_ID)


def _load_source_list(
    root: Path,
    metadata: dict,
    split: str,
    source: str,
    request_ids: set[str],
    catalog_ids: set[str],
    checksums: dict[str, str],
) -> pl.DataFrame:
    filename = f"{source}_{split}.parquet"
    path = root / filename
    if not path.is_file():
        raise FileNotFoundError(f"missing hybrid candidate list: {path}")
    frame = pl.read_parquet(path)
    if "label" in frame.columns:
        raise ValueError(f"{filename} contains a label column")
    if source in ("bm25", "dense"):
        expected = metadata.get("candidate_checksums", {}).get(
            f"{source}_{split}_sha256"
        )
        columns = CANDIDATE_COLUMNS
    else:
        expected = metadata.get("fusion_checksums", {}).get(f"rrf_{split}_sha256")
        columns = FUSED_COLUMNS
    if not expected or _frame_checksum(frame, columns) != expected:
        raise ValueError(f"{filename} checksum mismatch")
    missing = [c for c in CANDIDATE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{filename}: missing columns {missing}")
    selected = frame.select(CANDIDATE_COLUMNS)
    if selected["source"].null_count() or (selected["source"] != source).any():
        raise ValueError(f"{filename}: source must be {source!r}")
    if selected[REQUEST_ID].null_count() or selected[ITEM_ID].null_count():
        raise ValueError(f"{filename}: null keys")
    if selected["source_score"].null_count() or selected["source_rank"].null_count():
        raise ValueError(f"{filename}: null score or rank")
    if selected.select([REQUEST_ID, ITEM_ID]).n_unique() != selected.height:
        raise ValueError(f"{filename}: duplicate (request_id, item_id) pairs")
    unknown_requests = set(selected[REQUEST_ID].to_list()) - request_ids
    if unknown_requests:
        raise ValueError(f"{filename}: unknown request ids")
    unknown_items = set(selected[ITEM_ID].to_list()) - catalog_ids
    if unknown_items:
        raise ValueError(f"{filename}: unknown item ids")
    ranks = selected["source_rank"]
    if ranks.min() is not None and int(ranks.min()) < 1:
        raise ValueError(f"{filename}: source_rank must start at 1")
    if not selected["source_score"].cast(pl.Float64).is_finite().all():
        raise ValueError(f"{filename}: non-finite score")
    for (rid,), group in selected.group_by(REQUEST_ID):
        ordered = group.sort("source_rank")
        ranks_list = ordered["source_rank"].to_list()
        if ranks_list != list(range(1, ordered.height + 1)):
            raise ValueError(f"{filename}: source_rank not contiguous for {rid!r}")
        if ordered.height > 100:
            raise ValueError(f"{filename}: budget exceeds 100 for {rid!r}")
    checksums[f"hybrid/{filename}"] = _sha256_file(path)
    return selected.sort([REQUEST_ID, "source_rank"])


def _load_judged_pool_bm25(
    benchmark_root: Path,
    benchmark_meta: dict,
    split: str,
    request_ids: set[str],
    catalog_ids: set[str],
    checksums: dict[str, str],
    hybrid_requests: pl.DataFrame,
) -> pl.DataFrame:
    if split == "train":
        path = benchmark_root / "predictions" / "bm25" / "judged_pool.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"missing benchmark train judged_pool predictions: {path}")
        frame = pl.read_parquet(path)
        expected = benchmark_meta.get("prediction_checksums", {}).get(
            "bm25/judged_pool"
        )
        if not expected or _frame_checksum(
            frame, [REQUEST_ID, ITEM_ID, "score"]
        ) != expected:
            raise ValueError("benchmark bm25/judged_pool checksum mismatch")
        checksums["benchmark/predictions/bm25/judged_pool.parquet"] = _sha256_file(path)
    else:
        path = benchmark_root / "validation" / "predictions_judged_pool.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"missing benchmark validation judged_pool predictions: {path}"
            )
        if _sha256_file(path) != benchmark_meta.get("validation_checksums", {}).get(
            "predictions_judged_pool.parquet"
        ):
            raise ValueError("validation predictions_judged_pool.parquet checksum mismatch")
        frame = pl.read_parquet(path)
        if "method" not in frame.columns:
            raise ValueError("validation predictions_judged_pool missing method")
        frame = frame.filter(pl.col("method") == "bm25").select(
            [REQUEST_ID, ITEM_ID, "score"]
        )
        checksums[
            "benchmark/validation/predictions_judged_pool.parquet"
        ] = _sha256_file(path)
    if frame.height == 0:
        raise ValueError(f"empty BM25 judged_pool predictions for {split}")
    if frame[REQUEST_ID].null_count() or frame[ITEM_ID].null_count():
        raise ValueError("BM25 judged_pool contains null keys")
    if frame.select([REQUEST_ID, ITEM_ID]).n_unique() != frame.height:
        raise ValueError("BM25 judged_pool contains duplicate pairs")
    if set(frame[REQUEST_ID].to_list()) != request_ids:
        raise ValueError(f"BM25 judged_pool request ids differ from hybrid {split}")
    if set(frame[ITEM_ID].to_list()) - catalog_ids:
        raise ValueError(f"BM25 judged_pool contains unknown item ids ({split})")
    scores = frame["score"].cast(pl.Float64)
    if frame["score"].null_count() or not scores.is_finite().all():
        raise ValueError("BM25 judged_pool contains non-finite scores")
    ordered = frame.with_columns(scores.alias("source_score")).sort(
        [REQUEST_ID, "source_score", ITEM_ID], descending=[False, True, False]
    )
    ordered = ordered.with_columns(
        (pl.col(ITEM_ID).cum_count().over(REQUEST_ID)).cast(pl.Int64).alias("source_rank")
    ).with_columns(pl.lit("bm25").alias("source"))
    return ordered.select(CANDIDATE_COLUMNS).sort([REQUEST_ID, "source_rank"])


def _reference_hash(path: Path, meta: dict, stable: bool) -> str:
    if not stable:
        return _sha256_file(path)  # Совместимость с запусками формата 1.
    # Повторный evaluate родительского запуска меняет служебные поля.
    fields = {k: v for k, v in meta.items()
              if k not in {"timings", "peak_memory_bytes", "evaluation"}}
    payload = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_verified_hybrid_inputs(
    hybrid_run_dir: str | Path,
    *,
    benchmark_run_dir: str | Path | None,
    splits: list[str],
    sources: list[str],
    depths: list[int],
    expected_debug: bool,
    include_judgments: bool = False,
    stable_metadata: bool = True,
) -> VerifiedHybridInputs:
    root = Path(hybrid_run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"hybrid run directory not found: {root}")
    meta_path = root / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"hybrid metadata not found: {meta_path}")
    metadata = _read_json(meta_path)
    if metadata.get("debug") != bool(expected_debug):
        raise ValueError(
            f"hybrid debug mode {metadata.get('debug')!r} does not match "
            f"rerank debug={bool(expected_debug)}"
        )
    if metadata.get("test_used") is not False:
        raise ValueError("hybrid run must have test_used=false")
    split_id = metadata.get("split_id")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("hybrid metadata missing split_id")
    if not splits or any(s not in ALLOWED_SPLITS for s in splits) or len(set(splits)) != len(splits):
        raise ValueError("splits must be unique subset of train/validation")
    if (
        not sources
        or any(s not in ALLOWED_SOURCES for s in sources)
        or len(set(sources)) != len(sources)
    ):
        raise ValueError("sources must be unique subset of bm25/dense/rrf")
    if not depths or any(type(d) is not int or d <= 0 for d in depths):
        raise ValueError("depths must be positive ints")
    if len(set(depths)) != len(depths):
        raise ValueError("depths must be unique")
    checksums: dict[str, str] = {}

    catalog = _load_hybrid_catalog(root, metadata, checksums)
    catalog_ids = set(catalog[ITEM_ID].to_list())
    title_map = dict(catalog.select([ITEM_ID, "title"]).iter_rows())
    requests: dict[str, pl.DataFrame] = {}
    query_maps: dict[str, dict[str, str]] = {}
    for split in splits:
        req = _load_hybrid_requests(root, metadata, split, checksums)
        requests[split] = req
        query_maps[split] = dict(req.select([REQUEST_ID, "query_text"]).iter_rows())

    if "train" in requests and "validation" in requests:
        if set(query_maps["train"]) & set(query_maps["validation"]):
            raise ValueError("hybrid train/validation requests overlap")
    lists: dict[tuple[str, str], pl.DataFrame] = {}
    for split in splits:
        request_ids = set(requests[split][REQUEST_ID].to_list())
        for source in sources:
            lists[(split, source)] = _load_source_list(
                root,
                metadata,
                split,
                source,
                request_ids,
                catalog_ids,
                checksums,
            )

    judged_pool_lists: dict[str, pl.DataFrame] = {}
    benchmark_meta = None
    benchmark_root = Path(benchmark_run_dir) if benchmark_run_dir else None
    if benchmark_root is not None:
        if not benchmark_root.is_dir():
            raise FileNotFoundError(f"benchmark run directory not found: {benchmark_root}")
        bmeta_path = benchmark_root / "metadata.json"
        if not bmeta_path.is_file():
            raise FileNotFoundError(f"benchmark metadata not found: {bmeta_path}")
        benchmark_meta = _read_json(bmeta_path)
        if benchmark_meta.get("debug") != metadata.get("debug"):
            raise ValueError("benchmark debug mode differs from hybrid mode")
        if benchmark_meta.get("split_id") != split_id:
            raise ValueError("benchmark split_id differs from hybrid split_id")
        if benchmark_meta.get("test_used") is not False:
            raise ValueError("benchmark run must have test_used=false")
        bench_requests = pl.read_parquet(benchmark_root / "requests.parquet")
        if _frame_checksum(bench_requests, [REQUEST_ID, "query_text"]) != benchmark_meta.get(
            "checksums", {}
        ).get("requests_sha256"):
            raise ValueError("benchmark requests.parquet checksum mismatch")
        if "train" in requests and not bench_requests.sort(REQUEST_ID).select(
            [REQUEST_ID, "query_text"]
        ).equals(requests["train"]):
            raise ValueError("benchmark requests differ from hybrid train requests")
        if "validation" in requests:
            vdir = benchmark_root / "validation"
            required = ["metadata.json", "requests.parquet", "predictions_judged_pool.parquet"]
            if include_judgments:
                required.append("judgments.parquet")
            for name in required:
                path = vdir / name
                if not path.is_file():
                    raise FileNotFoundError(f"missing benchmark validation input: {path}")
                if _sha256_file(path) != benchmark_meta.get("validation_checksums", {}).get(name):
                    raise ValueError(f"benchmark validation/{name} checksum mismatch")
            if _read_json(vdir / "metadata.json") != benchmark_meta.get("validation"):
                raise ValueError("benchmark validation metadata mismatch")
            vreq = pl.read_parquet(vdir / "requests.parquet")
            if not vreq.sort(REQUEST_ID).select([REQUEST_ID, "query_text"]).equals(
                requests["validation"]
            ):
                raise ValueError("benchmark validation requests differ from hybrid validation")
        checksums["benchmark/metadata.json"] = _reference_hash(bmeta_path, benchmark_meta, stable_metadata)
        for split in splits:
            if split == "validation":
                checksums["benchmark/validation/metadata.json"] = _sha256_file(
                    benchmark_root / "validation" / "metadata.json"
                )
                checksums["benchmark/validation/requests.parquet"] = _sha256_file(
                    benchmark_root / "validation" / "requests.parquet"
                )
            judged_pool_lists[split] = _load_judged_pool_bm25(
                benchmark_root,
                benchmark_meta,
                split,
                set(requests[split][REQUEST_ID].to_list()),
                catalog_ids,
                checksums,
                requests[split],
            )

    judgments: dict[str, pl.DataFrame] = {}
    if include_judgments:
        for split in splits:
            path = root / f"judgments_{split}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"missing hybrid judgments: {path}")
            frame = pl.read_parquet(path)
            expected = metadata.get("checksums", {}).get(f"judgments_{split}_sha256")
            if not expected or _frame_checksum(frame, [REQUEST_ID, ITEM_ID, LABEL]) != expected:
                raise ValueError(f"judgments_{split}.parquet checksum mismatch")
            if frame[REQUEST_ID].null_count() or frame[ITEM_ID].null_count() or frame[LABEL].null_count():
                raise ValueError(f"judgments_{split} contains nulls")
            if frame.select([REQUEST_ID, ITEM_ID]).n_unique() != frame.height:
                raise ValueError(f"judgments_{split} contains duplicate pairs")
            if set(frame[REQUEST_ID].to_list()) - set(requests[split][REQUEST_ID].to_list()):
                raise ValueError(f"judgments_{split} contains outside requests")
            checksums[f"hybrid/judgments_{split}.parquet"] = _sha256_file(path)
            judgments[split] = frame.select([REQUEST_ID, ITEM_ID, LABEL]).sort(
                [REQUEST_ID, ITEM_ID]
            )
            if benchmark_root is not None:
                if split == "train":
                    bpath = benchmark_root / "judgments.parquet"
                    bframe = pl.read_parquet(bpath)
                    if _frame_checksum(bframe, [REQUEST_ID, ITEM_ID, LABEL]) != benchmark_meta.get(
                        "checksums", {}
                    ).get("judgments_sha256"):
                        raise ValueError("benchmark judgments.parquet checksum mismatch")
                    checksums["benchmark/judgments.parquet"] = _sha256_file(bpath)
                else:
                    bpath = benchmark_root / "validation" / "judgments.parquet"
                    bframe = pl.read_parquet(bpath)
                    checksums["benchmark/validation/judgments.parquet"] = _sha256_file(bpath)
                if not bframe.select([REQUEST_ID, ITEM_ID, LABEL]).sort(
                    [REQUEST_ID, ITEM_ID]
                ).equals(judgments[split]):
                    raise ValueError(f"benchmark judgments differ from hybrid judgments ({split})")
                if not judged_pool_lists[split].select([REQUEST_ID, ITEM_ID]).sort(
                    [REQUEST_ID, ITEM_ID]
                ).equals(judgments[split].select([REQUEST_ID, ITEM_ID]).sort([REQUEST_ID, ITEM_ID])):
                    raise ValueError(
                        f"BM25 judged_pool keys differ from judgments ({split})"
                    )

    metadata_sha = _reference_hash(meta_path, metadata, stable_metadata)
    return VerifiedHybridInputs(
        hybrid_dir=root,
        metadata=metadata,
        hybrid_metadata_sha256=metadata_sha,
        requests=requests,
        query_maps=query_maps,
        catalog=catalog,
        title_map=title_map,
        lists=lists,
        judged_pool_lists=judged_pool_lists,
        judged_pool_enabled=benchmark_root is not None,
        benchmark_metadata=benchmark_meta,
        input_checksums=checksums,
        judgments=judgments,
    )
