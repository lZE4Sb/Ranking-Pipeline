"""Сквозной поиск WANDS: retrieve -> rank -> evaluate по отдельным стадиям."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from src.data import (
    WANDS_LABELS,
    build_wands_dataset,
    load_wands_catalog,
    load_wands_requests,
    raw_file_sha256,
)
from src.data.contracts import ITEM_ID, REQUEST_ID
from src.features import (
    FEATURE_SCHEMA_VERSION,
    TOKENIZATION_SCHEME,
    build_features,
)
from src.metrics import evaluate_protocol
from src.ranking import (
    LoadedRanker,
    load_ranker_run,
    predict_loaded_ranker,
)
from src.retrieval.bm25 import (
    BM25Index,
    build_index,
    catalog_sha256,
    retrieve,
    score_pairs,
    validate_retrieval_candidates,
)

SEARCH_STAGES = ("retrieve", "rank", "evaluate", "all")
REQUEST_COLUMNS = [REQUEST_ID, "query_text"]
CATALOG_TEXT_COLUMNS = [ITEM_ID, "title"]
CANDIDATE_COLUMNS = [REQUEST_ID, ITEM_ID, "source", "source_score", "source_rank"]
SCORE_COLUMNS = [
    REQUEST_ID,
    ITEM_ID,
    "source",
    "source_score",
    "source_rank",
    "ranker_score",
    "ranker_rank",
]
RESULT_COLUMNS = [
    REQUEST_ID,
    ITEM_ID,
    "source_score",
    "ranker_score",
    "final_rank",
]


def _mode_name(debug: bool) -> str:
    return "debug" if debug else "full"


def default_search_output_dir(debug: bool) -> Path:
    return Path("outputs/wands/search") / _mode_name(debug)


def _ranker_artifact_dir(cfg, debug: bool, ranker_root=None) -> Path:
    root = Path(ranker_root if ranker_root is not None else cfg.search.ranker_root)
    return root / _mode_name(debug)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frame_checksum(frame: pl.DataFrame, columns: list[str]) -> str:
    ordered = frame.select(columns).sort(columns)
    buffer = io.StringIO()
    ordered.write_csv(buffer)
    return hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _require_checksum(metadata: dict, key: str):
    value = metadata.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"search run metadata is missing {key}; rerun the search stages "
            "in a new output directory"
        )
    return value


def _verify_checksum(
    frame: pl.DataFrame,
    columns: list[str],
    expected: str,
    filename: str,
    rerun_stage: str,
) -> None:
    actual = _frame_checksum(frame, columns)
    if actual != expected:
        raise ValueError(
            f"{filename} checksum mismatch; rerun stage {rerun_stage!r} "
            "in a new output directory"
        )


def _check_index_compatible(index: BM25Index, catalog: pl.DataFrame, cfg_retrieval) -> None:
    expected_sha = catalog_sha256(catalog.select([ITEM_ID, "title"]))
    expected_ids = tuple(sorted(catalog[ITEM_ID].to_list()))
    if (
        not isinstance(index, BM25Index)
        or index.catalog_sha256 != expected_sha
        or tuple(index.item_ids) != expected_ids
        or index.method != str(cfg_retrieval.method)
        or float(index.k1) != float(cfg_retrieval.k1)
        or float(index.b) != float(cfg_retrieval.b)
    ):
        raise ValueError(
            "provided BM25 index is incompatible with catalog or retrieval settings"
        )


def _metrics_config_fingerprint(cfg) -> tuple[dict, str]:
    metrics = cfg.metrics
    payload = {
        "ks": [int(k) for k in metrics.ks],
        "min_label": int(metrics.min_label),
        "names": [str(name) for name in metrics.names],
        "protocols": {
            str(protocol): [str(name) for name in names]
            for protocol, names in metrics.protocols.items()
        },
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return payload, digest


def _raw_fingerprint_from_cfg(cfg):
    try:
        hashes = raw_file_sha256(Path(cfg.data.raw_dir))
    except Exception:
        return None
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_run_id(run_id) -> str:
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    if len(run_id) > 128 or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError(
            "run_id must be a single safe path component: "
            "letters/digits/._- and start with alphanumeric"
        )
    return run_id


def _staging_dir(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=".staging-", dir=parent))


def _owned_files(metadata: dict) -> set[Path]:
    """Только файлы, принадлежащие конкретной версии поискового запуска."""
    if not metadata.get("retrieve_run_id") or not metadata.get("candidates_sha256"):
        raise FileExistsError("Unrecognized search output. Use a new directory.")
    names = {Path(name) for name in (
        "config.yaml", "metadata.json", "requests.parquet",
        "catalog_texts.parquet", "candidates.parquet",
    )}
    if "rank" in metadata.get("stages", []):
        k = metadata.get("top_files", {}).get("final_k")
        if type(k) is not int or k <= 0:
            raise FileExistsError("Unknown top files. Use a new directory.")
        names.update((Path("scores.parquet"), Path(f"top{k}_ranked.parquet"),
                      Path(f"top{k}_bm25.parquet")))
    if "evaluation" in metadata:
        for folder in ("judged_pool", "full_catalog"):
            for name in ("summary.json", "per_request.parquet", "stale.json"):
                names.add(Path(folder) / name)
        names.add(Path("full_catalog/recall_comparison.parquet"))
    return names


def _publish_staging(staging: Path, output_dir: Path, *, reset=False) -> None:
    """Один писатель. Откат при ошибке замены, metadata публикуется последней."""
    meta_path = output_dir / "metadata.json"
    previous = set()
    if meta_path.exists():
        try:
            old = _read_json(meta_path)
        except (ValueError, UnicodeError) as exc:
            raise FileExistsError("Unrecognized metadata. Use a new directory.") from exc
        if not isinstance(old, dict):
            raise FileExistsError("Unrecognized metadata. Use a new directory.")
        if reset and old.get("custom_run"):
            raise FileExistsError("Refusing to overwrite a custom run.")
        previous = _owned_files(old)
    staged = {f.relative_to(staging) for f in staging.rglob("*") if f.is_file()}
    new = _read_json(staging / "metadata.json")
    if reset:
        obsolete = previous - staged
    else:
        obsolete = previous - _owned_files(new)
        if "evaluate" in new["stages"]:
            obsolete.update(p for p in previous - staged if len(p.parts) == 2)
    order = sorted((staged | obsolete) - {Path("metadata.json")}) + [Path("metadata.json")]
    for rel in order:
        dst = output_dir / rel
        if (dst.is_symlink() or dst.parent.resolve() != output_dir.resolve() / rel.parent
                or (dst.exists() and (rel not in previous or not dst.is_file()))):
            raise FileExistsError(f"Refusing to overwrite unmanaged output: {dst}")

    backup = Path(tempfile.mkdtemp(prefix=".rollback-", dir=output_dir))
    changed = []
    try:
        for rel in order:
            dst = output_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            saved = backup / rel
            if dst.exists():
                saved.parent.mkdir(parents=True, exist_ok=True)
                os.replace(dst, saved)
            changed.append(rel)
            if rel in staged:
                os.replace(staging / rel, dst)
    except BaseException:
        # При ошибке самого отката каталог резервных файлов остаётся на диске.
        for rel in reversed(changed):
            if (backup / rel).exists():
                os.replace(backup / rel, output_dir / rel)
            else:
                (output_dir / rel).unlink(missing_ok=True)
        shutil.rmtree(backup, ignore_errors=True)
        raise
    shutil.rmtree(backup, ignore_errors=True)
    shutil.rmtree(staging, ignore_errors=True)


def _library_versions() -> dict:
    versions = {
        "python": __import__("platform").python_version(),
        "numpy": np.__version__,
        "polars": pl.__version__,
    }
    try:
        import catboost

        versions["catboost"] = catboost.__version__
    except ImportError:
        pass
    try:
        import bm25s

        versions["bm25s"] = getattr(bm25s, "__version__", "unknown")
    except ImportError:
        versions["bm25s"] = None
    return versions


def _retrieval_metadata(cfg) -> dict:
    r = cfg.retrieval
    return {
        "name": str(r.name),
        "method": str(r.method),
        "k1": float(r.k1),
        "b": float(r.b),
        "k": int(r.k),
        "tokenization_scheme": TOKENIZATION_SCHEME,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
    }


def _validation_requests(prepared) -> tuple[list[str], pl.DataFrame]:
    ids = prepared.request_splits.filter(pl.col("split") == "validation")[
        "request_id"
    ].to_list()
    requests = (
        prepared.dataset.requests.filter(pl.col("request_id").is_in(ids))
        .select([REQUEST_ID, "query_text"])
        .sort(REQUEST_ID)
    )
    if requests.height != len(ids):
        raise ValueError("validation request ids are not covered by dataset.requests")
    return ids, requests


def _load_catalog_texts(prepared, candidates: pl.DataFrame) -> pl.DataFrame:
    item_ids = sorted(candidates[ITEM_ID].unique().to_list()) if candidates.height else []
    if not item_ids:
        return pl.DataFrame(schema={ITEM_ID: pl.String, "title": pl.String})
    catalog = prepared.dataset.catalog
    return (
        catalog.filter(pl.col(ITEM_ID).is_in(item_ids))
        .select([ITEM_ID, "title"])
        .sort(ITEM_ID)
    )


def run_retrieve(cfg, prepared, output_dir: str | Path | None = None, *, index=None) -> dict:
    """Построить индекс BM25 и сохранить кандидатов/запросы/метаданные."""
    from main import _check_prepared_consistency

    _check_prepared_consistency(cfg, prepared)
    output_dir = Path(output_dir) if output_dir is not None else default_search_output_dir(prepared.debug)

    _val_ids, val_requests = _validation_requests(prepared)
    build_index_sec = 0.0
    if index is None:
        t0 = time.perf_counter()
        index = build_index(prepared.dataset.catalog, cfg.retrieval)
        build_index_sec = time.perf_counter() - t0
    else:
        _check_index_compatible(index, prepared.dataset.catalog, cfg.retrieval)
    t0 = time.perf_counter()
    candidates = retrieve(index, val_requests, k=int(cfg.retrieval.k))
    retrieve_sec = time.perf_counter() - t0
    catalog_texts = _load_catalog_texts(prepared, candidates)

    requests_checksum = _frame_checksum(val_requests, REQUEST_COLUMNS)
    catalog_texts_checksum = _frame_checksum(
        catalog_texts, CATALOG_TEXT_COLUMNS
    )
    candidates_checksum = _frame_checksum(candidates, CANDIDATE_COLUMNS)
    catalog_checksum = _frame_checksum(
        prepared.dataset.catalog.select([ITEM_ID]), [ITEM_ID]
    )
    raw_hashes = (
        __import__("src.data.wands", fromlist=["raw_file_sha256"]).raw_file_sha256(
            Path(cfg.data.raw_dir)
        )
        if cfg.data.adapter == "wands"
        else {}
    )
    retrieval_desc = {
        "adapter": prepared.adapter,
        "task": prepared.task,
        "debug": bool(prepared.debug),
        "split_seed": int(prepared.split_seed),
        "split_id": prepared.split_id,
        "source_mode": prepared.source_mode,
        "raw_fingerprint": prepared.raw_fingerprint,
        "retrieval": _retrieval_metadata(cfg),
        "requests_sha256": requests_checksum,
        "catalog_texts_sha256": catalog_texts_checksum,
        "candidates_sha256": candidates_checksum,
        "catalog_item_ids_sha256": catalog_checksum,
    }
    run_id = hashlib.sha256(
        json.dumps(retrieval_desc, sort_keys=True).encode("utf-8")
    ).hexdigest()
    metadata = {
        "run_id": run_id,
        "retrieve_run_id": run_id,
        "stages": ["retrieve"],
        "adapter": prepared.adapter,
        "task": prepared.task,
        "debug": bool(prepared.debug),
        "split_seed": int(prepared.split_seed),
        "split_id": prepared.split_id,
        "source_mode": prepared.source_mode,
        "raw_fingerprint": prepared.raw_fingerprint,
        "raw_sha256": raw_hashes,
        "catalog_rows": prepared.dataset.catalog.height,
        "catalog_item_ids_sha256": catalog_checksum,
        "tokenization_scheme": TOKENIZATION_SCHEME,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "retrieval": _retrieval_metadata(cfg),
        "requests_rows": val_requests.height,
        "requests_sha256": requests_checksum,
        "catalog_texts_rows": catalog_texts.height,
        "catalog_texts_sha256": catalog_texts_checksum,
        "candidates_rows": candidates.height,
        "candidates_requests": candidates[REQUEST_ID].n_unique(),
        "candidates_sha256": candidates_checksum,
        "timings": {
            "build_index_sec": build_index_sec,
            "retrieve_sec": retrieve_sec,
        },
        "library_versions": _library_versions(),
    }

    staging = _staging_dir(output_dir)
    try:
        val_requests.write_parquet(staging / "requests.parquet")
        catalog_texts.write_parquet(staging / "catalog_texts.parquet")
        candidates.write_parquet(staging / "candidates.parquet")
        OmegaConf.save(cfg, staging / "config.yaml")
        _write_json(staging / "metadata.json", metadata)
        _publish_staging(staging, output_dir, reset=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "output_dir": output_dir,
        "metadata": metadata,
        "candidates": candidates,
        "requests": val_requests,
        "catalog_texts": catalog_texts,
        "index": index,
    }


def _load_ranker_for_metadata(
    metadata: dict, ranker_dir: Path, *, require_split: bool = True
) -> LoadedRanker:
    loaded = load_ranker_run(Path(ranker_dir))
    artifact_metadata = loaded.metadata
    if "debug" in metadata and bool(artifact_metadata.get("debug")) != bool(
        metadata["debug"]
    ):
        raise ValueError(
            "ranker artifact debug mode does not match search run: "
            f"artifact={artifact_metadata.get('debug')}, run={metadata.get('debug')}"
        )
    if require_split and metadata.get("split_id") is not None and artifact_metadata.get(
        "split_id"
    ) != metadata.get("split_id"):
        raise ValueError(
            "ranker artifact split_id does not match search run split: "
            f"artifact={artifact_metadata.get('split_id')}, run={metadata.get('split_id')}"
        )
    return loaded


def _rank_frames(
    cfg,
    output_dir: Path,
    candidates: pl.DataFrame,
    requests: pl.DataFrame,
    catalog_texts: pl.DataFrame,
    metadata: dict,
    *,
    ranker_dir: Path,
    loaded: LoadedRanker | None = None,
    run_metadata_existing: bool = True,
) -> dict:
    t0 = time.perf_counter()
    if loaded is None:
        loaded = _load_ranker_for_metadata(metadata, ranker_dir)
    artifact_metadata = loaded.metadata

    keys = candidates.select([REQUEST_ID, ITEM_ID])
    cat_requests = requests.sort(REQUEST_ID)
    t_feat0 = time.perf_counter()
    features = build_features(keys, cat_requests, catalog_texts)
    feature_build_sec = time.perf_counter() - t_feat0
    t_pred0 = time.perf_counter()
    predictions = predict_loaded_ranker(loaded, features)
    predict_sec = time.perf_counter() - t_pred0
    if predictions.height != candidates.height:
        raise ValueError("prediction count differs from candidate count")
    if not predictions.select([REQUEST_ID, ITEM_ID]).sort(
        [REQUEST_ID, ITEM_ID]
    ).equals(keys.sort([REQUEST_ID, ITEM_ID])):
        raise ValueError("prediction key pairs differ from candidate key pairs")

    joined = candidates.join(
        predictions.rename({"score": "ranker_score"}),
        on=[REQUEST_ID, ITEM_ID],
        how="inner",
    )
    if joined.height != candidates.height:
        raise ValueError("ranking lost candidate pairs")
    joined = joined.sort(
        [REQUEST_ID, "ranker_score", ITEM_ID],
        descending=[False, True, False],
        maintain_order=True,
    ).with_columns(
        pl.col(ITEM_ID).cum_count().over(REQUEST_ID).cast(pl.Int64).alias("ranker_rank")
    )
    scores = joined.sort([REQUEST_ID, ITEM_ID])
    top_k = int(cfg.search.top_k)
    top_bm25 = (
        candidates.filter(pl.col("source_rank") <= top_k)
        .select([REQUEST_ID, ITEM_ID, "source_score", "source_rank"])
        .sort([REQUEST_ID, "source_rank"])
    )
    top_ranked = (
        scores.filter(pl.col("ranker_rank") <= top_k)
        .select(
            [
                REQUEST_ID,
                ITEM_ID,
                "source_score",
                "source_rank",
                "ranker_score",
                "ranker_rank",
            ]
        )
        .sort([REQUEST_ID, "ranker_rank"])
    )
    rank_sec = time.perf_counter() - t0

    top_bm25_name = f"top{top_k}_bm25.parquet"
    top_ranked_name = f"top{top_k}_ranked.parquet"
    scores.write_parquet(output_dir / "scores.parquet")
    top_bm25.write_parquet(output_dir / top_bm25_name)
    top_ranked.write_parquet(output_dir / top_ranked_name)
    metadata_top_files = {
        "bm25": top_bm25_name,
        "ranked": top_ranked_name,
        "final_k": top_k,
    }

    metadata = dict(metadata)
    stages = list(metadata.get("stages", []))
    if "rank" not in stages:
        stages.append("rank")
    metadata["stages"] = stages
    metadata["ranker"] = {
        "model_name": artifact_metadata.get("model_name"),
        "loss_function": artifact_metadata.get("loss_function"),
        "random_seed": artifact_metadata.get("random_seed"),
        "feature_names": list(loaded.feature_names),
        "tokenization_scheme": loaded.tokenization_scheme,
        "feature_schema_version": loaded.feature_schema_version,
        "artifact_split_id": artifact_metadata.get("split_id"),
        "artifact_debug": artifact_metadata.get("debug"),
        "artifact_sha256": artifact_metadata.get("artifact_sha256"),
    }
    metadata["predictions_rows"] = scores.height
    metadata["top_files"] = metadata_top_files
    metadata["scores_sha256"] = _frame_checksum(scores, SCORE_COLUMNS)
    timings = dict(metadata.get("timings", {}))
    timings["rank_sec"] = rank_sec
    timings["feature_build_sec"] = feature_build_sec
    timings["predict_sec"] = predict_sec
    metadata["timings"] = timings
    metadata["rank_run_id"] = hashlib.sha256(
        json.dumps(
            {
                "retrieve_run_id": metadata.get("retrieve_run_id", metadata.get("run_id")),
                "artifact_sha256": artifact_metadata.get("artifact_sha256"),
                "top_k": top_k,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    if run_metadata_existing:
        metadata["run_id"] = metadata["rank_run_id"]
    OmegaConf.save(cfg, output_dir / "config.yaml")
    _write_json(output_dir / "metadata.json", metadata)
    return {
        "output_dir": output_dir,
        "metadata": metadata,
        "scores": scores,
        "top_bm25": top_bm25,
        "top_ranked": top_ranked,
    }


def run_rank(
    cfg,
    output_dir: str | Path | None = None,
    *,
    ranker_dir: str | Path | None = None,
) -> dict:
    """Стадия rank: читает сохранённые пары/тексты/артефакт без индекса и разметки."""
    output_dir = Path(output_dir) if output_dir is not None else default_search_output_dir(cfg.general.debug)
    metadata_path = output_dir / "metadata.json"
    required = [
        metadata_path,
        output_dir / "requests.parquet",
        output_dir / "catalog_texts.parquet",
        output_dir / "candidates.parquet",
    ]
    missing = [str(path.name) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Для стадии rank не хватает файлов запуска {output_dir}: {missing}"
        )
    metadata = _read_json(metadata_path)
    if bool(metadata.get("debug")) != bool(cfg.general.debug):
        raise ValueError(
            "search run debug mode does not match config: "
            f"run={metadata.get('debug')}, config={cfg.general.debug}"
        )
    saved_retrieval = metadata.get("retrieval")
    current_retrieval = _retrieval_metadata(cfg)
    if saved_retrieval != current_retrieval:
        raise ValueError("retrieval config differs from saved search run")
    requests = pl.read_parquet(output_dir / "requests.parquet")
    catalog_texts = pl.read_parquet(output_dir / "catalog_texts.parquet")
    candidates = pl.read_parquet(output_dir / "candidates.parquet")
    _verify_checksum(
        requests,
        REQUEST_COLUMNS,
        _require_checksum(metadata, "requests_sha256"),
        "requests.parquet",
        "retrieve",
    )
    _verify_checksum(
        catalog_texts,
        CATALOG_TEXT_COLUMNS,
        _require_checksum(metadata, "catalog_texts_sha256"),
        "catalog_texts.parquet",
        "retrieve",
    )
    _verify_checksum(
        candidates,
        CANDIDATE_COLUMNS,
        _require_checksum(metadata, "candidates_sha256"),
        "candidates.parquet",
        "retrieve",
    )
    validate_retrieval_candidates(
        candidates, requests, k=int(cfg.retrieval.k), catalog=None
    )
    if ranker_dir is None:
        ranker_dir = _ranker_artifact_dir(cfg, bool(metadata["debug"]))
    else:
        ranker_dir = Path(ranker_dir)
    loaded = _load_ranker_for_metadata(metadata, ranker_dir)
    metadata = dict(metadata)
    metadata["stages"] = [
        s for s in metadata.get("stages", []) if s not in ("rank", "evaluate")
    ]
    staging = _staging_dir(output_dir)
    try:
        result = _rank_frames(
            cfg,
            staging,
            candidates,
            requests,
            catalog_texts,
            metadata,
            ranker_dir=ranker_dir,
            loaded=loaded,
            run_metadata_existing=True,
        )
        if metadata.get("evaluation") is not None:
            current = result["metadata"]
            current["evaluation"] = dict(
                current["evaluation"], stale=True, stale_reason="rank updated scores; rerun evaluate"
            )
            for folder in ("judged_pool", "full_catalog"):
                (staging / folder).mkdir()
                _write_json(staging / folder / "stale.json", {
                    "stale": True, "reason": current["evaluation"]["stale_reason"]
                })
            _write_json(staging / "metadata.json", current)
        _publish_staging(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    result["output_dir"] = output_dir
    return result


def rank_custom_candidates(
    cfg,
    candidates: pl.DataFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    *,
    run_id: str,
    output_dir: str | Path | None = None,
    ranker_dir: str | Path | None = None,
    top_k: int | None = None,
) -> dict:
    """Явно подать изменённую таблицу кандидатов как новый запуск с своим run_id."""
    run_id = _validate_run_id(run_id)
    if top_k is not None:
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive int")
        if top_k > int(cfg.retrieval.k):
            raise ValueError("top_k must be <= retrieval.k")
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        cfg.search.top_k = top_k
    debug = bool(cfg.general.debug)
    if output_dir is None:
        runs_root = (default_search_output_dir(debug) / "runs").resolve()
        target = (runs_root / run_id).resolve()
        if target.parent != runs_root:
            raise ValueError("run_id escapes the runs root directory")
        if target.exists():
            raise FileExistsError(f"custom run_id already exists: {run_id}")
        stage_parent = runs_root
    else:
        target = Path(output_dir)
        if target.is_dir() and any(target.iterdir()):
            raise FileExistsError(f"output_dir is already occupied: {target}")
        if target.exists() and not target.is_dir():
            raise FileExistsError(f"output_dir is a file: {target}")
        stage_parent = target.parent

    r = cfg.retrieval
    req_df = requests.select([REQUEST_ID, "query_text"]).sort(REQUEST_ID)
    cat_df = catalog.select([ITEM_ID, "title"]).sort(ITEM_ID)
    validate_retrieval_candidates(
        candidates, req_df, k=int(r.k), catalog=cat_df
    )
    cand_df = candidates.sort([REQUEST_ID, "source_rank"])
    needed_items = sorted(cand_df[ITEM_ID].unique().to_list())
    texts = (
        cat_df.filter(pl.col(ITEM_ID).is_in(needed_items))
        if needed_items
        else pl.DataFrame(schema={ITEM_ID: pl.String, "title": pl.String})
    )
    if ranker_dir is None:
        ranker_dir = _ranker_artifact_dir(cfg, debug)
    loaded = load_ranker_run(Path(ranker_dir))
    if bool(loaded.metadata.get("debug")) != debug:
        raise ValueError("ranker artifact debug mode does not match config")

    metadata = {
        "run_id": run_id,
        "retrieve_run_id": run_id,
        "custom_run": True,
        "stages": ["retrieve"],
        "adapter": str(cfg.data.adapter),
        "task": str(cfg.data.task),
        "debug": debug,
        "split_seed": int(cfg.general.seed),
        "split_id": loaded.metadata.get("split_id"),
        "source_mode": str(cfg.data.get("source_mode", "local")),
        "raw_fingerprint": _raw_fingerprint_from_cfg(cfg),
        "retrieval": _retrieval_metadata(cfg),
        "tokenization_scheme": TOKENIZATION_SCHEME,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "requests_rows": req_df.height,
        "requests_sha256": _frame_checksum(req_df, REQUEST_COLUMNS),
        "catalog_texts_rows": texts.height,
        "catalog_texts_sha256": _frame_checksum(
            texts, CATALOG_TEXT_COLUMNS
        ),
        "candidates_rows": cand_df.height,
        "candidates_sha256": _frame_checksum(cand_df, CANDIDATE_COLUMNS),
        "timings": {"build_index_sec": 0.0, "retrieve_sec": 0.0},
        "library_versions": _library_versions(),
    }
    staging = _staging_dir(stage_parent)
    try:
        req_df.write_parquet(staging / "requests.parquet")
        texts.write_parquet(staging / "catalog_texts.parquet")
        cand_df.write_parquet(staging / "candidates.parquet")
        OmegaConf.save(cfg, staging / "config.yaml")
        _write_json(staging / "metadata.json", metadata)
        result = _rank_frames(
            cfg,
            staging,
            cand_df,
            req_df,
            texts,
            metadata,
            ranker_dir=Path(ranker_dir),
            loaded=loaded,
            run_metadata_existing=False,
        )
        if target.exists() and target.is_dir():
            target.rmdir()
        shutil.move(str(staging), str(target))
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    result["output_dir"] = target
    return result


def _metric_records(
    protocol: str,
    method: str,
    result_map: dict,
    *,
    slice_name: str = "validation",
) -> tuple[list[dict], list[pl.DataFrame]]:
    records = []
    frames = []
    for metric_name, result in result_map.items():
        records.append(
            {
                "slice": slice_name,
                "protocol": protocol,
                "method": method,
                "metric": result.metric,
                "k": result.k,
                "min_label": result.min_label,
                "value": result.value,
                "n_total": result.n_total,
                "n_scored": result.n_scored,
                "exclusions": result.exclusions,
                "diagnostics": result.diagnostics,
            }
        )
        frames.append(
            result.per_request.select(
                [REQUEST_ID, "value", "status"]
            ).with_columns(
                pl.lit(protocol).alias("protocol"),
                pl.lit(method).alias("method"),
                pl.lit(result.metric).alias("metric"),
                pl.lit(result.k).cast(pl.Int64).alias("k"),
                pl.lit(result.min_label).cast(pl.Int64).alias("min_label"),
            )
        )
    return records, frames


def run_evaluate(
    cfg,
    prepared,
    output_dir: str | Path | None = None,
    *,
    index=None,
) -> dict:
    """Два отдельных отчёта на validation: judged_pool и full_catalog."""
    from main import _check_prepared_consistency

    _check_prepared_consistency(cfg, prepared)
    output_dir = Path(output_dir) if output_dir is not None else default_search_output_dir(prepared.debug)
    metadata_path = output_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Нет metadata.json в {output_dir}; сначала выполните retrieve/rank")
    metadata = _read_json(metadata_path)
    if bool(metadata.get("debug")) != bool(prepared.debug):
        raise ValueError("search run debug mode does not match prepared dataset")
    for field_name, expected in (
        ("adapter", prepared.adapter),
        ("task", prepared.task),
        ("split_seed", int(prepared.split_seed)),
        ("split_id", prepared.split_id),
        ("source_mode", prepared.source_mode),
        ("raw_fingerprint", prepared.raw_fingerprint),
    ):
        if metadata.get(field_name) != expected:
            raise ValueError(
                f"search run {field_name} does not match prepared dataset; "
                "rerun search in a new output directory"
            )
    current_retrieval = _retrieval_metadata(cfg)
    if metadata.get("retrieval") != current_retrieval:
        raise ValueError(
            "retrieval parameters differ from saved search run; "
            "rerun retrieve and rank in a new output directory"
        )
    if metadata.get("tokenization_scheme") != TOKENIZATION_SCHEME or metadata.get(
        "feature_schema_version"
    ) != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            "tokenization/feature schema differs from saved search run; "
            "rerun in a new output directory"
        )
    for key in (
        "requests_sha256",
        "catalog_texts_sha256",
        "candidates_sha256",
        "scores_sha256",
    ):
        _require_checksum(metadata, key)
    for filename in (
        "requests.parquet",
        "catalog_texts.parquet",
        "candidates.parquet",
        "scores.parquet",
    ):
        if not (output_dir / filename).exists():
            raise FileNotFoundError(
                f"Для стадии evaluate не хватает {filename}; выполните retrieve и rank"
            )
    if metadata.get("top_files", {}).get("final_k") != cfg.search.top_k:
        raise ValueError("search.top_k differs from saved ranking. Rerun rank before evaluate.")
    if "ranker" not in metadata:
        raise ValueError("search run is not ranked; выполните rank")

    debug = bool(prepared.debug)
    loaded = load_ranker_run(_ranker_artifact_dir(cfg, debug))
    if bool(loaded.metadata.get("debug")) != debug:
        raise ValueError("ranker artifact debug mode does not match search run")
    if loaded.metadata.get("split_id") != prepared.split_id:
        raise ValueError("ranker artifact split_id does not match search run")
    if metadata["ranker"].get("artifact_sha256") != loaded.metadata.get(
        "artifact_sha256"
    ):
        raise ValueError("ranker artifact changed since rank; rerun rank stage")

    val_ids, val_requests = _validation_requests(prepared)
    val_judgments = prepared.judgments.filter(pl.col("split") == "validation").select(
        [REQUEST_ID, ITEM_ID, "label"]
    )
    candidates = pl.read_parquet(output_dir / "candidates.parquet")
    saved_requests = pl.read_parquet(output_dir / "requests.parquet")
    catalog_texts = pl.read_parquet(output_dir / "catalog_texts.parquet")
    scores = pl.read_parquet(output_dir / "scores.parquet")
    _verify_checksum(
        saved_requests,
        REQUEST_COLUMNS,
        metadata["requests_sha256"],
        "requests.parquet",
        "retrieve",
    )
    _verify_checksum(
        catalog_texts,
        CATALOG_TEXT_COLUMNS,
        metadata["catalog_texts_sha256"],
        "catalog_texts.parquet",
        "retrieve",
    )
    _verify_checksum(
        candidates,
        CANDIDATE_COLUMNS,
        metadata["candidates_sha256"],
        "candidates.parquet",
        "retrieve",
    )
    _verify_checksum(
        scores,
        SCORE_COLUMNS,
        metadata["scores_sha256"],
        "scores.parquet",
        "rank",
    )
    validate_retrieval_candidates(
        candidates,
        saved_requests,
        k=int(cfg.retrieval.k),
        catalog=prepared.dataset.catalog,
    )
    candidate_base = candidates.select(CANDIDATE_COLUMNS).sort([REQUEST_ID, ITEM_ID])
    score_base = scores.select(CANDIDATE_COLUMNS).sort([REQUEST_ID, ITEM_ID])
    if candidate_base.height != score_base.height or not candidate_base.equals(
        score_base
    ):
        raise ValueError(
            "scores.parquet does not match candidates.parquet; rerun rank stage"
        )
    expected_order = (
        scores.sort(
            [REQUEST_ID, "ranker_score", ITEM_ID],
            descending=[False, True, False],
            maintain_order=True,
        )
        .with_columns(
            pl.col(ITEM_ID).cum_count().over(REQUEST_ID).cast(pl.Int64).alias("rank_expected")
        )
        .select([REQUEST_ID, ITEM_ID, "ranker_rank", "rank_expected"])
    )
    if not expected_order["ranker_rank"].equals(expected_order["rank_expected"]):
        raise ValueError(
            "ranker_rank does not match sorting by ranker_score/item_id; rerun rank stage"
        )

    if index is None:
        index = build_index(prepared.dataset.catalog, cfg.retrieval)
    else:
        _check_index_compatible(index, prepared.dataset.catalog, cfg.retrieval)

    ks = list(cfg.metrics.ks)
    min_label = cfg.metrics.min_label
    judged_metrics = list(cfg.metrics.protocols.get("judged_pool", []))
    full_metrics = list(cfg.metrics.protocols.get("full_catalog", []))
    if not judged_metrics or not full_metrics:
        raise ValueError("search evaluation requires both judged_pool and full_catalog metrics")

    # judged_pool: все размеченные пары validation.
    judged_keys = val_judgments.select([REQUEST_ID, ITEM_ID])
    bm25_pair_scores = score_pairs(index, val_requests, judged_keys).rename(
        {"score": "score"}
    )
    judged_features = build_features(
        judged_keys, prepared.dataset.requests, prepared.dataset.catalog
    )
    cat_pair_preds = predict_loaded_ranker(loaded, judged_features)
    judged_pool_records = []
    judged_pool_frames = []
    for k in ks:
        for method, preds in (
            ("bm25", bm25_pair_scores),
            ("catboost", cat_pair_preds),
        ):
            result = evaluate_protocol(
                "judged_pool",
                val_ids,
                preds,
                val_judgments,
                k=k,
                min_label=min_label,
                metrics=judged_metrics,
            )
            recs, frames = _metric_records("judged_pool", method, result)
            judged_pool_records.extend(recs)
            judged_pool_frames.extend(frames)
    # full_catalog: BM25 top-K кандидаты и та же сотня после CatBoost.
    full_predictions = {
        "bm25": candidates.select(
            [REQUEST_ID, ITEM_ID, pl.col("source_score").alias("score")]
        ),
        "bm25_catboost": scores.select(
            [REQUEST_ID, ITEM_ID, pl.col("ranker_score").alias("score")]
        ),
    }
    full_records = []
    full_frames = []
    full_results: dict[str, dict[int, dict]] = {}
    for k in ks:
        full_results[str(k)] = {}
        for method, preds in full_predictions.items():
            result = evaluate_protocol(
                "full_catalog",
                val_ids,
                preds,
                val_judgments,
                k=k,
                min_label=min_label,
                metrics=full_metrics,
            )
            full_results[str(k)][method] = result
            recs, frames = _metric_records("full_catalog", method, result)
            full_records.extend(recs)
            full_frames.extend(frames)

    recall_analysis = None
    cmp10 = None
    if "recall" in full_metrics:
        budget_k = int(cfg.retrieval.k)
        final_k = int(cfg.search.top_k)

        def _recall_results(k: int) -> dict:
            key = str(k)
            existing = full_results.get(key)
            if (
                existing
                and "bm25" in existing
                and "bm25_catboost" in existing
                and "recall" in existing["bm25"]
                and "recall" in existing["bm25_catboost"]
            ):
                return existing
            results = {}
            for method, preds in full_predictions.items():
                results[method] = evaluate_protocol(
                    "full_catalog",
                    val_ids,
                    preds,
                    val_judgments,
                    k=k,
                    min_label=min_label,
                    metrics=["recall"],
                )
            return results

        budget_results = _recall_results(budget_k)
        rec_budget_bm25 = budget_results["bm25"]["recall"].per_request
        rec_budget_ranked = budget_results["bm25_catboost"]["recall"].per_request
        cmp_budget = rec_budget_bm25.rename(
            {"value": "bm25", "status": "status_bm25"}
        ).join(
            rec_budget_ranked.rename({"value": "ranked", "status": "status_ranked"}),
            on=REQUEST_ID,
            how="inner",
        )
        for row in cmp_budget.to_dicts():
            same_status = row["status_bm25"] == row["status_ranked"]
            same_value = (row["bm25"] is None and row["ranked"] is None) or (
                row["bm25"] is not None
                and row["ranked"] is not None
                and abs(float(row["bm25"]) - float(row["ranked"])) <= 1e-12
            )
            if not (same_status and same_value):
                raise ValueError(
                    f"Recall@{budget_k} changed after ranking for request "
                    f"{row['request_id']}"
                )

        final_results = _recall_results(final_k)
        rec_final_bm25 = final_results["bm25"]["recall"].per_request
        rec_final_ranked = final_results["bm25_catboost"]["recall"].per_request
        cmp_final = rec_final_bm25.rename(
            {"value": "bm25", "status": "status_bm25"}
        ).join(
            rec_final_ranked.rename({"value": "ranked", "status": "status_ranked"}),
            on=REQUEST_ID,
            how="inner",
        )
        scored_final = cmp_final.filter(
            (pl.col("status_bm25") == "scored")
            & (pl.col("status_ranked") == "scored")
        ).with_columns((pl.col("ranked") - pl.col("bm25")).alias("delta"))
        improved = int((scored_final["delta"] > 1e-12).sum())
        degraded = int((scored_final["delta"] < -1e-12).sum())
        unchanged = int(scored_final.height - improved - degraded)
        zero_budget = sorted(
            rec_budget_bm25.filter(
                (pl.col("status") == "scored") & (pl.col("value") == 0.0)
            )[REQUEST_ID].to_list()
        )
        recall_analysis = {
            "candidate_budget": budget_k,
            "final_k": final_k,
            "recall_at_budget_equal_before_after": True,
            "recall_at_budget_scored_requests": int(
                rec_budget_bm25.filter(pl.col("status") == "scored").height
            ),
            "zero_recall_at_budget_among_with_exact": len(zero_budget),
            "zero_recall_at_budget_requests": zero_budget,
            "recall_at_final_k_improved": improved,
            "recall_at_final_k_unchanged": unchanged,
            "recall_at_final_k_degraded": degraded,
        }
        if budget_k == 100 and final_k == 10:
            recall_analysis.update(
                {
                    "recall100_equal_before_after": True,
                    "recall100_scored_requests": recall_analysis[
                        "recall_at_budget_scored_requests"
                    ],
                    "zero_recall100_among_with_exact": len(zero_budget),
                    "zero_recall100_requests": zero_budget,
                    "recall10_improved": improved,
                    "recall10_unchanged": unchanged,
                    "recall10_degraded": degraded,
                }
            )
        cmp10 = cmp_final

    metrics_payload, metrics_sha = _metrics_config_fingerprint(cfg)
    evaluation_descriptor = {
        "final_k": int(cfg.search.top_k),
        "run_id": metadata.get("run_id"),
        "retrieve_run_id": metadata.get("retrieve_run_id"),
        "rank_run_id": metadata.get("rank_run_id"),
        "split_id": metadata.get("split_id"),
        "debug": debug,
        "scores_sha256": metadata.get("scores_sha256"),
        "candidates_sha256": metadata.get("candidates_sha256"),
        "requests_sha256": metadata.get("requests_sha256"),
        "catalog_texts_sha256": metadata.get("catalog_texts_sha256"),
        "retrieval": current_retrieval,
        "metrics": metrics_payload,
        "metrics_sha256": metrics_sha,
        "ranker_artifact_sha256": metadata["ranker"].get("artifact_sha256"),
        "raw_fingerprint": prepared.raw_fingerprint,
        "source_mode": prepared.source_mode,
    }
    evaluation_id = hashlib.sha256(
        json.dumps(evaluation_descriptor, sort_keys=True).encode("utf-8")
    ).hexdigest()
    metadata = dict(metadata)
    stages = list(metadata.get("stages", []))
    if "evaluate" not in stages:
        stages.append("evaluate")
    metadata["stages"] = stages
    metadata["evaluate_timings"] = {}
    metadata["evaluation"] = {
        "evaluation_id": evaluation_id,
        "metrics_sha256": metrics_sha,
        "scores_sha256": metadata.get("scores_sha256"),
        "ranker_artifact_sha256": metadata["ranker"].get("artifact_sha256"),
        "stale": False,
    }
    staging = _staging_dir(output_dir)
    try:
        jp_dir = staging / "judged_pool"
        fc_dir = staging / "full_catalog"
        jp_dir.mkdir(parents=True, exist_ok=True)
        fc_dir.mkdir(parents=True, exist_ok=True)
        _write_json(
            jp_dir / "summary.json",
            {
                "protocol": "judged_pool",
                "split": "validation",
                "n_requests": len(val_ids),
                "metadata": {
                    "run_id": metadata.get("run_id"),
                    "split_id": metadata.get("split_id"),
                    "debug": debug,
                    "min_label": min_label,
                    "evaluation_id": evaluation_id,
                    "metrics_sha256": metrics_sha,
                },
                "records": judged_pool_records,
            },
        )
        pl.concat(judged_pool_frames, how="vertical").write_parquet(
            jp_dir / "per_request.parquet"
        )
        if cmp10 is not None:
            cmp10.write_parquet(fc_dir / "recall_comparison.parquet")
        _write_json(
            fc_dir / "summary.json",
            {
                "protocol": "full_catalog",
                "split": "validation",
                "n_requests": len(val_ids),
                "metadata": {
                    "run_id": metadata.get("run_id"),
                    "split_id": metadata.get("split_id"),
                    "debug": debug,
                    "min_label": min_label,
                    "evaluation_id": evaluation_id,
                    "metrics_sha256": metrics_sha,
                },
                "records": full_records,
                "recall_analysis": recall_analysis,
            },
        )
        pl.concat(full_frames, how="vertical").write_parquet(
            fc_dir / "per_request.parquet"
        )
        _write_json(staging / "metadata.json", metadata)
        _publish_staging(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "output_dir": output_dir,
        "judged_pool": judged_pool_records,
        "full_catalog": full_records,
        "recall_analysis": recall_analysis,
    }


def run_search(
    cfg,
    prepared=None,
    *,
    stage: str = "all",
    output_dir: str | Path | None = None,
) -> dict:
    """Оркестратор стадий поиска retrieve/rank/evaluate/all."""
    if stage not in SEARCH_STAGES:
        raise ValueError(f"stage must be one of {SEARCH_STAGES}, got {stage!r}")
    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else default_search_output_dir(bool(cfg.general.debug))
    )
    result: dict = {"output_dir": output_dir, "stage": stage}
    if stage != "rank" and prepared is None:
        raise ValueError(f"stage {stage} requires prepared dataset")
    if stage == "all":
        # Публикуем результат только после успешного выполнения всех трёх стадий.
        work = _staging_dir(output_dir)
        try:
            result["retrieve"] = run_retrieve(cfg, prepared, work)
            result["rank"] = run_rank(cfg, work)
            result["evaluate"] = run_evaluate(
                cfg, prepared, work, index=result["retrieve"]["index"]
            )
            _publish_staging(work, output_dir, reset=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        for key in ("retrieve", "rank", "evaluate"):
            result[key]["output_dir"] = output_dir
    elif stage == "retrieve":
        result["retrieve"] = run_retrieve(cfg, prepared, output_dir)
    elif stage == "rank":
        result["rank"] = run_rank(cfg, output_dir)
    else:
        result["evaluate"] = run_evaluate(cfg, prepared, output_dir)
    return result


def _search_text_loaders(cfg):
    processed = (
        Path(cfg.data.processed_dir) if cfg.data.get("processed_dir") else None
    )
    raw = Path(cfg.data.raw_dir) if cfg.data.get("raw_dir") else None
    mode = str(cfg.data.get("source_mode", "pinned"))
    return processed, raw, mode


def _load_catalog_from_cfg(cfg) -> pl.DataFrame:
    processed, raw, mode = _search_text_loaders(cfg)
    return load_wands_catalog(processed_dir=processed, raw_dir=raw, source_mode=mode)


def search_query(
    cfg,
    query_text: str,
    *,
    top_k: int | None = None,
    request_id: str = "__query__",
    ranker_dir: str | Path | None = None,
    catalog: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Независимый вызов поиска для произвольной фразы (без judgments)."""
    if not isinstance(query_text, str):
        raise TypeError("query_text must be a string")
    limit = cfg.search.top_k if top_k is None else top_k
    if type(limit) is not int or limit <= 0:
        raise ValueError("top_k must be a positive int")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("request_id must be a non-empty string")
    if catalog is None:
        catalog = _load_catalog_from_cfg(cfg)
    request = pl.DataFrame({REQUEST_ID: [request_id], "query_text": [query_text]})
    index = build_index(catalog, cfg.retrieval)
    candidates = retrieve(index, request, k=int(cfg.retrieval.k))
    if candidates.height == 0:
        return pl.DataFrame(
            schema={
                REQUEST_ID: pl.String,
                ITEM_ID: pl.String,
                "source_score": pl.Float64,
                "ranker_score": pl.Float64,
                "final_rank": pl.Int64,
            }
        )
    keys = candidates.select([REQUEST_ID, ITEM_ID])
    features = build_features(keys, request, catalog)
    loaded = load_ranker_run(
        Path(ranker_dir)
        if ranker_dir is not None
        else _ranker_artifact_dir(cfg, bool(cfg.general.debug))
    )
    preds = predict_loaded_ranker(loaded, features)
    ranked = candidates.join(
        preds.rename({"score": "ranker_score"}), on=[REQUEST_ID, ITEM_ID], how="inner"
    )
    if ranked.height != candidates.height:
        raise ValueError("ranking lost candidate pairs")
    ranked = ranked.sort(
        ["ranker_score", "item_id"],
        descending=[True, False],
        maintain_order=True,
    ).with_columns(
        (pl.int_range(pl.len()) + 1).cast(pl.Int64).alias("final_rank")
    )
    return ranked.filter(pl.col("final_rank") <= limit).select(RESULT_COLUMNS)


def rank_new_pairs(
    cfg,
    keys: pl.DataFrame,
    *,
    requests: pl.DataFrame | None = None,
    catalog: pl.DataFrame | None = None,
    ranker_dir: str | Path | None = None,
) -> pl.DataFrame:
    """Независимый вызов ранжирования внешней таблицы пар без разметки."""
    missing = [col for col in (REQUEST_ID, ITEM_ID) if col not in keys.columns]
    if missing:
        raise ValueError(f"keys: missing required columns {missing}")
    if keys.height == 0:
        return pl.DataFrame(
            schema={REQUEST_ID: pl.String, ITEM_ID: pl.String, "score": pl.Float64}
        )
    if requests is None:
        processed, raw, mode = _search_text_loaders(cfg)
        requests = load_wands_requests(processed_dir=processed, raw_dir=raw, source_mode=mode)
    if catalog is None:
        catalog = _load_catalog_from_cfg(cfg)
    features = build_features(keys.select([REQUEST_ID, ITEM_ID]), requests, catalog)
    loaded = load_ranker_run(
        Path(ranker_dir)
        if ranker_dir is not None
        else _ranker_artifact_dir(cfg, bool(cfg.general.debug))
    )
    return predict_loaded_ranker(loaded, features)
