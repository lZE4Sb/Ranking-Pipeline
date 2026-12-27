"""Точка входа: загрузка и валидация конфига, подготовка данных, сводки."""

import argparse
import hashlib
import json
import math
import re
import sys
import os
from dataclasses import dataclass
from pathlib import Path

if sys.platform == "win32":
    _conda_lib = Path(sys.prefix) / "Library" / "bin"
    if _conda_lib.is_dir() and str(_conda_lib) not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = str(_conda_lib) + os.pathsep + os.environ.get("PATH", "")

import polars as pl
from omegaconf import DictConfig, ListConfig, OmegaConf

from src.baselines import make_baseline
from src.data import (
    DEFAULT_LABELS,
    WANDS_LABELS,
    assign_splits,
    attach_split,
    build_wands_dataset,
    load_or_create_wands_splits,
    make_synthetic_dataset,
    raw_file_sha256,
    select_debug_groups,
    splits_checksum,
    validate_dataset,
)
from src.env import seed_everything
from src.features import (
    FEATURE_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    TOKENIZATION_SCHEME,
    build_features,
)
from src.metrics import METRICS, PROTOCOL_METRICS, evaluate_protocol

VALID_TASKS = {"search", "provided", "personal", "item"}


@dataclass(frozen=True)
class PreparedDataset:
    adapter: str
    task: str
    dataset: object
    request_splits: pl.DataFrame
    candidates: pl.DataFrame | None
    judgments: pl.DataFrame
    debug: bool
    split_seed: int
    split_id: str
    source_mode: str
    raw_fingerprint: str
    split_fractions: tuple[float, float, float]
    debug_fraction: float


def _raw_fingerprint(raw_dir: str | Path) -> str:
    hashes = raw_file_sha256(raw_dir)
    payload = json.dumps(hashes, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _split_fractions(cfg: DictConfig) -> tuple[float, float, float]:
    split = cfg.data.split
    return (
        float(split.train_fraction),
        float(split.validation_fraction),
        float(split.test_fraction),
    )


def _section(root: DictConfig, name: str) -> DictConfig:
    if name not in root:
        raise ValueError(f"missing required section '{name}'")
    value = root[name]
    if not isinstance(value, DictConfig):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _field(section: DictConfig, path: str):
    if path.split(".")[-1] not in section:
        raise ValueError(f"missing required field '{path}'")
    return section[path.split(".")[-1]]


def _validate_general(root: DictConfig) -> None:
    general = _section(root, "general")

    seed = _field(general, "general.seed")
    if type(seed) is not int:
        raise TypeError(f"general.seed must be an int, got {type(seed).__name__}")
    if not 0 <= seed < 2**32:
        raise ValueError(f"general.seed must be in [0, 2**32), got {seed}")

    debug = _field(general, "general.debug")
    if type(debug) is not bool:
        raise TypeError(f"general.debug must be a bool, got {type(debug).__name__}")


def _is_number(value) -> bool:
    return type(value) in (int, float)


def _validate_data(root: DictConfig) -> None:
    data = _section(root, "data")

    adapter = _field(data, "data.adapter")
    if type(adapter) is not str or not adapter.strip():
        raise TypeError(f"data.adapter must be a non-empty str, got {adapter!r}")

    task = _field(data, "data.task")
    if type(task) is not str or task not in VALID_TASKS:
        raise ValueError(f"data.task must be one of {sorted(VALID_TASKS)}, got {task!r}")

    supported = {("synthetic", "search"), ("wands", "search")}
    if (adapter, task) not in supported:
        raise NotImplementedError(
            f"adapter/task combination {adapter!r}/{task!r} is not implemented; "
            f"supported: {sorted(supported)}"
        )

    if adapter == "wands":
        for field_name in ("raw_dir", "processed_dir"):
            value = _field(data, f"data.{field_name}")
            if type(value) is not str or not value.strip():
                raise TypeError(
                    f"data.{field_name} must be a non-empty str, got {value!r}"
                )
        source_mode = data.get("source_mode", "pinned")
        if source_mode not in ("pinned", "local"):
            raise ValueError(
                "data.source_mode must be 'pinned' or 'local', "
                f"got {source_mode!r}"
            )

    labels = _field(data, "data.labels")
    if not isinstance(labels, DictConfig) or len(labels) == 0:
        raise ValueError("data.labels must be a non-empty mapping")
    seen: set[int] = set()
    for name, value in labels.items():
        if type(name) is not str or not name:
            raise ValueError("data.labels keys must be non-empty strings")
        if type(value) is not int:
            raise TypeError(
                f"data.labels.{name} must be an int, got {type(value).__name__}"
            )
        if value in seen:
            raise ValueError(f"data.labels has duplicate value {value}")
        seen.add(value)

    split = _field(data, "data.split")
    if not isinstance(split, DictConfig):
        raise TypeError(f"data.split must be a mapping, got {type(split).__name__}")
    fractions: dict[str, float] = {}
    for name in (
        "train_fraction",
        "validation_fraction",
        "test_fraction",
        "debug_fraction",
    ):
        value = _field(split, f"data.split.{name}")
        if not _is_number(value):
            raise TypeError(
                f"data.split.{name} must be a number, got {type(value).__name__}"
            )
        if name == "debug_fraction":
            if not 0 < value <= 1:
                raise ValueError(f"data.split.{name} must be in (0, 1], got {value}")
        elif not 0 <= value <= 1:
            raise ValueError(f"data.split.{name} must be in [0, 1], got {value}")
        fractions[name] = float(value)
    total = (
        fractions["train_fraction"]
        + fractions["validation_fraction"]
        + fractions["test_fraction"]
    )
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"data.split fractions must sum to 1, got {total}")


def _validate_retrieval(root: DictConfig) -> None:
    if "retrieval" not in root:
        return
    retrieval = _section(root, "retrieval")
    name = _field(retrieval, "retrieval.name")
    if name != "bm25":
        raise ValueError(f"retrieval.name must be 'bm25', got {name!r}")
    method = _field(retrieval, "retrieval.method")
    if method != "lucene":
        raise ValueError(f"retrieval.method must be 'lucene', got {method!r}")
    k1 = _field(retrieval, "retrieval.k1")
    if not _is_number(k1) or not math.isfinite(k1) or k1 < 0:
        raise ValueError(f"retrieval.k1 must be finite and >= 0, got {k1!r}")
    b = _field(retrieval, "retrieval.b")
    if not _is_number(b) or not math.isfinite(b) or not 0 <= b <= 1:
        raise ValueError(f"retrieval.b must be finite in [0, 1], got {b!r}")
    k = _field(retrieval, "retrieval.k")
    if type(k) is not int or k <= 0:
        raise ValueError(f"retrieval.k must be a positive int, got {k!r}")


def _validate_search(root: DictConfig) -> None:
    if "search" not in root:
        return
    if "model" in root:
        raise ValueError("search and model training cannot be combined in one profile")
    if "retrieval" not in root:
        raise ValueError("search profile requires a retrieval section")
    search = _section(root, "search")
    ranker_root = _field(search, "search.ranker_root")
    if type(ranker_root) is not str or not ranker_root.strip():
        raise TypeError(
            f"search.ranker_root must be a non-empty str, got {ranker_root!r}"
        )
    top_k = _field(search, "search.top_k")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError(f"search.top_k must be a positive int, got {top_k!r}")
    retrieval_k = root["retrieval"]["k"]
    if top_k > retrieval_k:
        raise ValueError(
            f"search.top_k ({top_k}) must be <= retrieval.k ({retrieval_k})"
        )


def _validate_metrics(root: DictConfig) -> None:
    metrics = _section(root, "metrics")

    ks = _field(metrics, "metrics.ks")
    if not isinstance(ks, ListConfig) or len(ks) == 0:
        raise ValueError("metrics.ks must be a non-empty list of positive ints")
    seen_ks: set[int] = set()
    for k in ks:
        if type(k) is not int or k <= 0:
            raise ValueError(f"metrics.ks entries must be positive ints, got {k!r}")
        if k in seen_ks:
            raise ValueError(f"metrics.ks has duplicate value {k}")
        seen_ks.add(k)

    min_label = _field(metrics, "metrics.min_label")
    if type(min_label) is not int:
        raise TypeError(
            f"metrics.min_label must be an int, got {type(min_label).__name__}"
        )

    names = _field(metrics, "metrics.names")
    if not isinstance(names, ListConfig) or len(names) == 0:
        raise ValueError("metrics.names must be a non-empty list")
    seen_names: set[str] = set()
    for name in names:
        if type(name) is not str or name not in METRICS:
            raise ValueError(f"metrics.names contains unknown metric {name!r}")
        if name in seen_names:
            raise ValueError(f"metrics.names has duplicate value {name!r}")
        seen_names.add(name)

    protocols = _field(metrics, "metrics.protocols")
    if not isinstance(protocols, DictConfig):
        raise TypeError(
            f"metrics.protocols must be a mapping, got {type(protocols).__name__}"
        )
    adapter = root["data"]["adapter"]
    for protocol, metric_list in protocols.items():
        if (
            protocol == "full_catalog"
            and adapter == "wands"
            and "retrieval" not in root
        ):
            raise ValueError(
                "protocol 'full_catalog' is not available for wands "
                "without a candidate source"
            )
        if protocol not in PROTOCOL_METRICS:
            raise ValueError(
                f"metrics.protocols contains unknown protocol {protocol!r}"
            )
        if not isinstance(metric_list, ListConfig) or len(metric_list) == 0:
            raise ValueError(
                f"metrics.protocols.{protocol} must be a non-empty list"
            )
        allowed = PROTOCOL_METRICS[protocol]
        for name in metric_list:
            if name not in METRICS:
                raise ValueError(
                    f"metrics.protocols.{protocol} contains unknown metric {name!r}"
                )
            if name not in allowed:
                raise ValueError(
                    f"metric {name!r} is not allowed in protocol {protocol!r}"
                )
            if name not in seen_names:
                raise ValueError(
                    f"metric {name!r} in protocol {protocol!r} "
                    "is missing from metrics.names"
                )


def _validate_model(root: DictConfig) -> None:
    model = _section(root, "model")
    name = _field(model, "model.name")
    if name != "catboost_ranker":
        raise ValueError(f"model.name must be 'catboost_ranker', got {name!r}")
    loss = _field(model, "model.loss_function")
    if type(loss) is not str or not loss.strip():
        raise TypeError(f"model.loss_function must be a non-empty str, got {loss!r}")
    for field_name in ("iterations", "depth", "thread_count"):
        value = _field(model, f"model.{field_name}")
        if type(value) is not int or value <= 0:
            raise ValueError(f"model.{field_name} must be a positive int, got {value!r}")
    learning_rate = _field(model, "model.learning_rate")
    if not _is_number(learning_rate) or learning_rate <= 0:
        raise ValueError(f"model.learning_rate must be a positive number, got {learning_rate!r}")
    random_seed = _field(model, "model.random_seed")
    if type(random_seed) is not int:
        raise TypeError(f"model.random_seed must be an int, got {type(random_seed).__name__}")
    task_type = _field(model, "model.task_type")
    if task_type != "CPU":
        raise ValueError(f"model.task_type must be 'CPU', got {task_type!r}")
    drop = _field(model, "model.drop_constant_train_groups")
    if type(drop) is not bool:
        raise TypeError(
            "model.drop_constant_train_groups must be a bool, "
            f"got {type(drop).__name__}"
        )


def _validate_feature_experiment(root: DictConfig) -> None:
    if "feature_experiment" not in root:
        return
    if "model" not in root:
        raise ValueError("feature_experiment requires a model section")
    if "retrieval" not in root:
        raise ValueError("feature_experiment requires a retrieval section")
    if "search" in root:
        raise ValueError("feature_experiment cannot be combined with search profile")
    exp = _section(root, "feature_experiment")
    versions = _field(exp, "feature_experiment.versions")
    if not isinstance(versions, ListConfig) or len(versions) == 0:
        raise ValueError("feature_experiment.versions must be a non-empty list")
    seen: set[str] = set()
    for version in versions:
        if type(version) is not str or version not in ("v1", "v2"):
            raise ValueError(
                f"feature_experiment.versions entries must be 'v1' or 'v2', got {version!r}"
            )
        if version in seen:
            raise ValueError(f"feature_experiment.versions has duplicate {version!r}")
        seen.add(version)
    top_k = _field(exp, "feature_experiment.top_k")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError(
            f"feature_experiment.top_k must be a positive int, got {top_k!r}"
        )
    retrieval_k = int(root["retrieval"]["k"])
    if top_k > retrieval_k:
        raise ValueError(
            f"feature_experiment.top_k ({top_k}) must be <= retrieval.k ({retrieval_k})"
        )
    output_root = _field(exp, "feature_experiment.output_root")
    if type(output_root) is not str or not output_root.strip():
        raise TypeError(
            f"feature_experiment.output_root must be a non-empty str, got {output_root!r}"
        )
    run_id = _field(exp, "feature_experiment.run_id")
    if (
        type(run_id) is not str
        or not run_id
        or len(run_id) > 128
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id)
    ):
        raise ValueError(
            "feature_experiment.run_id must be a safe single path component"
        )


def _validate_benchmark(root: DictConfig) -> None:
    if "benchmark" not in root:
        return
    if "model" in root or "search" in root or "feature_experiment" in root:
        raise ValueError(
            "benchmark profile cannot be combined with model/search/feature_experiment"
        )
    if "retrieval" not in root:
        raise ValueError("benchmark requires a retrieval section")
    from src.benchmark.models import MODEL_REGISTRY

    b = _section(root, "benchmark")
    models = _field(b, "benchmark.models")
    if not isinstance(models, ListConfig) or len(models) == 0:
        raise ValueError("benchmark.models must be a non-empty list")
    seen: set[str] = set()
    for model in models:
        if type(model) is not str or model not in MODEL_REGISTRY:
            raise ValueError(
                f"benchmark.models contains unknown model {model!r}; "
                f"available: {sorted(MODEL_REGISTRY)}"
            )
        if model in seen:
            raise ValueError(f"benchmark.models has duplicate {model!r}")
        seen.add(model)
    top_k = _field(b, "benchmark.top_k")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError(f"benchmark.top_k must be a positive int, got {top_k!r}")
    if top_k > int(root["retrieval"]["k"]):
        raise ValueError("benchmark.top_k must be <= retrieval.k")
    if top_k not in root.metrics.ks:
        raise ValueError("benchmark.top_k must be in metrics.ks")
    for protocol, metric in (("full_catalog", "recall"), ("judged_pool", "ndcg")):
        if metric not in root.metrics.protocols.get(protocol, []):
            raise ValueError(f"benchmark requires {metric} in metrics.protocols.{protocol}")
    folds = _field(b, "benchmark.folds")
    if type(folds) is not int or folds < 2:
        raise ValueError(f"benchmark.folds must be an int >= 2, got {folds!r}")
    fold_seed = _field(b, "benchmark.fold_seed")
    if type(fold_seed) is not int:
        raise TypeError("benchmark.fold_seed must be an int")
    max_pairs = _field(b, "benchmark.pairlogit_max_pairs")
    if type(max_pairs) is not int or max_pairs <= 0:
        raise ValueError("benchmark.pairlogit_max_pairs must be a positive int")
    for name in models:
        limit = MODEL_REGISTRY[name].get("max_pairs")
        if limit is not None and max_pairs != limit:
            raise ValueError(f"benchmark.pairlogit_max_pairs must match {name}")
    output_root = _field(b, "benchmark.output_root")
    if type(output_root) is not str or not output_root.strip():
        raise TypeError("benchmark.output_root must be a non-empty str")
    run_id = _field(b, "benchmark.run_id")
    if (
        type(run_id) is not str
        or not run_id
        or len(run_id) > 128
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id)
    ):
        raise ValueError("benchmark.run_id must be a safe single path component")
    reference_path = b.get("validation_reference_artifact", None)
    if reference_path is not None and (
        type(reference_path) is not str or not reference_path.strip()
    ):
        raise TypeError(
            "benchmark.validation_reference_artifact must be a non-empty str or null"
        )

    catboost = _field(b, "benchmark.catboost")
    if not isinstance(catboost, DictConfig):
        raise TypeError("benchmark.catboost must be a mapping")
    for name in ("iterations", "depth", "thread_count"):
        value = _field(catboost, f"benchmark.catboost.{name}")
        if type(value) is not int or value <= 0:
            raise ValueError(f"benchmark.catboost.{name} must be a positive int")
    lr = _field(catboost, "benchmark.catboost.learning_rate")
    if not _is_number(lr) or lr <= 0:
        raise ValueError("benchmark.catboost.learning_rate must be positive")
    seed = _field(catboost, "benchmark.catboost.random_seed")
    if type(seed) is not int:
        raise TypeError("benchmark.catboost.random_seed must be an int")
    task_type = _field(catboost, "benchmark.catboost.task_type")
    if task_type != "CPU":
        raise ValueError("benchmark.catboost.task_type must be 'CPU'")

    lightgbm = _field(b, "benchmark.lightgbm")
    if not isinstance(lightgbm, DictConfig):
        raise TypeError("benchmark.lightgbm must be a mapping")
    for name in (
        "n_estimators",
        "learning_rate",
        "num_leaves",
        "max_depth",
        "random_state",
        "n_jobs",
        "verbosity",
    ):
        value = _field(lightgbm, f"benchmark.lightgbm.{name}")
        if name == "learning_rate":
            if not _is_number(value) or value <= 0:
                raise ValueError("benchmark.lightgbm.learning_rate must be positive")
        elif type(value) is not int:
            raise TypeError(f"benchmark.lightgbm.{name} must be an int")
    if int(lightgbm.num_leaves) <= 0 or int(lightgbm.max_depth) <= 0:
        raise ValueError("benchmark.lightgbm tree sizes must be positive")
    if int(lightgbm.n_jobs) <= 0 or int(lightgbm.n_estimators) <= 0:
        raise ValueError("benchmark.lightgbm n_jobs/n_estimators must be positive")
    for flag in ("deterministic", "force_col_wise"):
        value = _field(lightgbm, f"benchmark.lightgbm.{flag}")
        if type(value) is not bool:
            raise TypeError(f"benchmark.lightgbm.{flag} must be a bool")
    label_gain = _field(lightgbm, "benchmark.lightgbm.label_gain")
    if not isinstance(label_gain, ListConfig) or not all(
        type(v) is int for v in label_gain
    ):
        raise ValueError("benchmark.lightgbm.label_gain must be a list of ints")

    if "loss_function" in catboost or "objective" in lightgbm:
        raise ValueError("benchmark loss_function and objective are set by the model registry")
    mlflow = _field(b, "benchmark.mlflow")
    if not isinstance(mlflow, DictConfig):
        raise TypeError("benchmark.mlflow must be a mapping")
    tracking_uri = _field(mlflow, "benchmark.mlflow.tracking_uri")
    if type(tracking_uri) is not str or not tracking_uri.strip():
        raise TypeError("benchmark.mlflow.tracking_uri must be a non-empty str")
    experiment_name = _field(mlflow, "benchmark.mlflow.experiment_name")
    if type(experiment_name) is not str or not experiment_name.strip():
        raise TypeError(
            "benchmark.mlflow.experiment_name must be a non-empty str"
        )
    artifact_location = mlflow.get("artifact_location", None)
    if artifact_location is not None and (
        type(artifact_location) is not str or not artifact_location.strip()
    ):
        raise TypeError(
            "benchmark.mlflow.artifact_location must be a non-empty str or null"
        )


def _validate_hybrid(root: DictConfig) -> None:
    if "hybrid" not in root:
        return
    for other in ("model", "search", "feature_experiment", "benchmark"):
        if other in root:
            raise ValueError(
                "hybrid profile cannot be combined with model/search/"
                "feature_experiment/benchmark"
            )
    if "retrieval" not in root:
        raise ValueError("hybrid requires a retrieval section")
    h = _section(root, "hybrid")
    output_root = _field(h, "hybrid.output_root")
    if type(output_root) is not str or not output_root.strip():
        raise TypeError("hybrid.output_root must be a non-empty str")
    run_id = _field(h, "hybrid.run_id")
    if (
        type(run_id) is not str
        or not run_id
        or run_id in (".", "..")
        or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id)
    ):
        raise ValueError("hybrid.run_id must be a safe single path component")
    input_limit = _field(h, "hybrid.input_rank_limit")
    if type(input_limit) is not int or input_limit <= 0:
        raise ValueError(
            f"hybrid.input_rank_limit must be a positive int, got {input_limit!r}"
        )
    rrf_top_k = _field(h, "hybrid.rrf_top_k")
    if type(rrf_top_k) is not int or rrf_top_k <= 0:
        raise ValueError(f"hybrid.rrf_top_k must be a positive int, got {rrf_top_k!r}")
    if rrf_top_k > 2 * input_limit:
        raise ValueError("hybrid.rrf_top_k cannot exceed 2 * input_rank_limit")
    diag_limit = _field(h, "hybrid.diagnostic_rank_limit")
    if type(diag_limit) is not int or diag_limit <= 0:
        raise ValueError(
            f"hybrid.diagnostic_rank_limit must be a positive int, got {diag_limit!r}"
        )
    if diag_limit > input_limit:
        raise ValueError(
            "hybrid.diagnostic_rank_limit must be <= hybrid.input_rank_limit"
        )
    constant = _field(h, "hybrid.rrf_constant")
    if not _is_number(constant) or not math.isfinite(constant) or constant <= 0:
        raise ValueError(
            f"hybrid.rrf_constant must be finite and > 0, got {constant!r}"
        )
    retrieval_k = root["retrieval"].get("k")
    if retrieval_k != input_limit:
        raise ValueError(
            "retrieval.k must equal hybrid.input_rank_limit "
            f"({retrieval_k!r} != {input_limit!r})"
        )
    benchmark_dir = _field(h, "hybrid.benchmark_dir")
    if benchmark_dir is not None and (
        type(benchmark_dir) is not str or not benchmark_dir.strip()
    ):
        raise TypeError("hybrid.benchmark_dir must be a non-empty str or null")
    source_run_id = h.get("source_run_id")
    if source_run_id is not None and (
        type(source_run_id) is not str
        or not source_run_id
        or source_run_id in (".", "..")
        or not re.fullmatch(r"[A-Za-z0-9._-]+", source_run_id)
    ):
        raise ValueError("hybrid.source_run_id must be a safe path component or null")

    d = _section(root, "dense")
    mode = _field(d, "dense.mode")
    if mode not in ("generate", "import"):
        raise ValueError(f"dense.mode must be 'generate' or 'import', got {mode!r}")
    for name in ("model", "revision", "cache_dir", "model_cache_dir"):
        value = _field(d, f"dense.{name}")
        if type(value) is not str or not value.strip():
            raise TypeError(f"dense.{name} must be a non-empty str")
    dim = _field(d, "dense.dim")
    if type(dim) is not int or dim <= 0:
        raise ValueError(f"dense.dim must be a positive int, got {dim!r}")
    batch_size = _field(d, "dense.batch_size")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError(f"dense.batch_size must be a positive int, got {batch_size!r}")
    max_length = _field(d, "dense.max_length")
    if type(max_length) is not int or max_length <= 0:
        raise ValueError(
            f"dense.max_length must be a positive int, got {max_length!r}"
        )
    precision = _field(d, "dense.precision")
    if precision != "fp32":
        raise ValueError(f"dense.precision must be 'fp32', got {precision!r}")
    device = _field(d, "dense.device")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"dense.device must be 'cpu' or 'cuda', got {device!r}")
    query_prefix = _field(d, "dense.query_prefix")
    if type(query_prefix) is not str:
        raise TypeError("dense.query_prefix must be a string")
    if mode == "generate":
        from src.retrieval.embeddings import (
            BGE_DIM,
            BGE_MODEL,
            BGE_QUERY_PREFIX,
            BGE_REVISION,
        )

        if str(d.model) != BGE_MODEL:
            raise ValueError(f"dense.model must be {BGE_MODEL!r}")
        if str(d.revision) != BGE_REVISION:
            raise ValueError(f"dense.revision must be {BGE_REVISION!r}")
        if int(d.dim) != BGE_DIM:
            raise ValueError(f"dense.dim must be {BGE_DIM}")
        if str(d.query_prefix) != BGE_QUERY_PREFIX:
            raise ValueError("dense.query_prefix must match the fixed BGE prefix")
    else:
        for name in ("query_vectors_path", "item_vectors_path"):
            value = _field(d, f"dense.{name}")
            if type(value) is not str or not value.strip():
                raise TypeError(
                    f"dense.{name} must be a non-empty str for import mode"
                )

    metrics = _section(root, "metrics")
    protocols = _field(metrics, "metrics.protocols")
    if not isinstance(protocols, DictConfig):
        raise TypeError("metrics.protocols must be a mapping")
    if metrics.min_label != 2 or root.data.labels.get("Exact") != 2:
        raise ValueError("hybrid Exact diagnostics require metrics.min_label=2 and Exact=2")
    if "judged_pool" in protocols:
        raise ValueError("hybrid must not compare judged_pool on truncated lists")
    full = protocols.get("full_catalog")
    if not full:
        raise ValueError("hybrid requires metrics.protocols.full_catalog")
    if set(full) != {"recall", "mrr", "judged"}:
        raise ValueError(
            "hybrid metrics.protocols.full_catalog must be [recall, mrr, judged]"
        )
    ks = {int(k) for k in metrics.ks}
    if not {10, 100}.issubset(ks):
        raise ValueError("hybrid metrics.ks must include 10 and 100")


def _validate_rerank(root: DictConfig) -> None:
    if "rerank" not in root:
        return
    for other in ("model", "search", "feature_experiment", "benchmark", "hybrid"):
        if other in root:
            raise ValueError(
                "rerank profile cannot be combined with model/search/"
                "feature_experiment/benchmark/hybrid"
            )
    if "retrieval" not in root:
        raise ValueError("rerank profile requires retrieval/metrics context")
    from src.rerank.model import (
        CE_MAX_LENGTH,
        CE_MODEL,
        CE_REVISION,
    )

    r = _section(root, "rerank")
    for name in ("output_root", "hybrid_run"):
        value = _field(r, f"rerank.{name}")
        if type(value) is not str or not value.strip():
            raise TypeError(f"rerank.{name} must be a non-empty str")
    benchmark_run = _field(r, "rerank.judged_pool_benchmark_run")
    if benchmark_run is not None and (
        type(benchmark_run) is not str or not benchmark_run.strip()
    ):
        raise TypeError(
            "rerank.judged_pool_benchmark_run must be a non-empty str or null"
        )
    run_id = _field(r, "rerank.run_id")
    if (
        type(run_id) is not str
        or not run_id
        or run_id in (".", "..")
        or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id)
    ):
        raise ValueError("rerank.run_id must be a safe single path component")
    source_run_id = r.get("source_run_id")
    if source_run_id is not None and (
        type(source_run_id) is not str
        or not source_run_id
        or source_run_id in (".", "..")
        or not re.fullmatch(r"[A-Za-z0-9._-]+", source_run_id)
    ):
        raise ValueError("rerank.source_run_id must be a safe path component or null")
    sources = _field(r, "rerank.sources")
    if not isinstance(sources, ListConfig) or len(sources) == 0:
        raise ValueError("rerank.sources must be a non-empty list")
    seen_sources: set[str] = set()
    for source in sources:
        if source not in ("bm25", "dense", "rrf"):
            raise ValueError(
                f"rerank.sources contains unsupported source {source!r}"
            )
        if source in seen_sources:
            raise ValueError(f"rerank.sources has duplicate {source!r}")
        seen_sources.add(source)
    depths = _field(r, "rerank.depths")
    if not isinstance(depths, ListConfig) or len(depths) == 0:
        raise ValueError("rerank.depths must be a non-empty list")
    seen_depths: set[int] = set()
    for depth in depths:
        if type(depth) is not int or depth <= 0:
            raise ValueError(f"rerank.depths entries must be positive ints, got {depth!r}")
        if depth in seen_depths:
            raise ValueError(f"rerank.depths has duplicate {depth}")
        seen_depths.add(depth)
    splits = r.get("splits", ["train", "validation"])
    if not isinstance(splits, ListConfig) or len(splits) == 0:
        raise ValueError("rerank.splits must be a non-empty list")
    seen_splits: set[str] = set()
    for split in splits:
        if split not in ("train", "validation"):
            raise ValueError("rerank.splits may contain only train/validation")
        if split in seen_splits:
            raise ValueError(f"rerank.splits has duplicate {split!r}")
        seen_splits.add(split)

    model_name = _field(r, "rerank.model")
    if model_name != CE_MODEL:
        raise ValueError(f"rerank.model must be {CE_MODEL!r}")
    revision = _field(r, "rerank.revision")
    if revision != CE_REVISION:
        raise ValueError(f"rerank.revision must be {CE_REVISION!r}")
    device = _field(r, "rerank.device")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"rerank.device must be 'cpu' or 'cuda', got {device!r}")
    max_length = _field(r, "rerank.max_length")
    if type(max_length) is not int or max_length != CE_MAX_LENGTH:
        raise ValueError(f"rerank.max_length must be {CE_MAX_LENGTH}")
    batch_size = _field(r, "rerank.batch_size")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError(f"rerank.batch_size must be a positive int, got {batch_size!r}")
    precision = _field(r, "rerank.precision")
    if precision != "fp32":
        raise ValueError(f"rerank.precision must be 'fp32', got {precision!r}")
    cache_dir = _field(r, "rerank.cache_dir")
    if type(cache_dir) is not str or not cache_dir.strip():
        raise TypeError("rerank.cache_dir must be a non-empty str")
    model_cache_dir = r.get("model_cache_dir")
    if model_cache_dir is not None and (
        type(model_cache_dir) is not str or not model_cache_dir.strip()
    ):
        raise TypeError("rerank.model_cache_dir must be a non-empty str or null")
    local_model = r.get("local_model")
    if local_model is not None and (
        type(local_model) is not str or not local_model.strip()
    ):
        raise TypeError("rerank.local_model must be a non-empty str or null")

    metrics = _section(root, "metrics")
    if int(metrics.min_label) != 2 or root.data.labels.get("Exact") != 2:
        raise ValueError("rerank requires metrics.min_label=2 and Exact=2")
    protocols = _field(metrics, "metrics.protocols")
    if not isinstance(protocols, DictConfig):
        raise TypeError("metrics.protocols must be a mapping")
    full = protocols.get("full_catalog")
    if not full or set(full) != {"recall", "mrr", "judged"}:
        raise ValueError(
            "rerank metrics.protocols.full_catalog must be [recall, mrr, judged]"
        )
    judged = protocols.get("judged_pool")
    if not judged or list(judged) != ["ndcg"]:
        raise ValueError("rerank metrics.protocols.judged_pool must be [ndcg]")
    ks = {int(k) for k in metrics.ks}
    if not {10, 100}.issubset(ks):
        raise ValueError("rerank metrics.ks must include 10 and 100")


def _validate_policies(root: DictConfig) -> None:
    if "policies" not in root:
        return
    for other in ("model", "search", "feature_experiment", "benchmark", "hybrid", "rerank"):
        if other in root:
            raise ValueError(
                "policies profile cannot be combined with model/search/"
                "feature_experiment/benchmark/hybrid/rerank"
            )
    if "retrieval" not in root:
        raise ValueError("policies profile requires retrieval/metrics context")
    from src.policies.policy import parse_restrictions

    p = _section(root, "policies")
    for name in ("rerank_run", "catalog_path", "output_root"):
        value = _field(p, f"policies.{name}")
        if type(value) is not str or not value.strip():
            raise TypeError(f"policies.{name} must be a non-empty str")
    run_id = _field(p, "policies.run_id")
    if (
        type(run_id) is not str
        or not run_id
        or run_id in (".", "..")
        or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id)
    ):
        raise ValueError("policies.run_id must be a safe single path component")
    source_run_id = p.get("source_run_id")
    if source_run_id is not None and (
        type(source_run_id) is not str
        or not source_run_id
        or source_run_id in (".", "..")
        or not re.fullmatch(r"[A-Za-z0-9._-]+", source_run_id)
    ):
        raise ValueError("policies.source_run_id must be a safe path component or null")
    splits = p.get("splits", ["train"])
    if not isinstance(splits, ListConfig) or len(splits) == 0:
        raise ValueError("policies.splits must be a non-empty list")
    seen_splits: set[str] = set()
    for split in splits:
        if split not in ("train", "validation"):
            raise ValueError("policies.splits may contain only train/validation")
        if split in seen_splits:
            raise ValueError(f"policies.splits has duplicate {split!r}")
        seen_splits.add(split)
    head_size = _field(p, "policies.head_size")
    if type(head_size) is not int or head_size <= 0:
        raise ValueError(f"policies.head_size must be a positive int, got {head_size!r}")
    top_k = _field(p, "policies.top_k")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError(f"policies.top_k must be a positive int, got {top_k!r}")
    if top_k > head_size:
        raise ValueError("policies.top_k must be <= policies.head_size")
    sources = _field(p, "policies.sources")
    if not isinstance(sources, ListConfig) or len(sources) == 0:
        raise ValueError("policies.sources must be a non-empty list")
    seen_names: set[str] = set()
    for item in sources:
        if not isinstance(item, DictConfig):
            raise TypeError("policies.sources entries must be mappings")
        name = item.get("name")
        if type(name) is not str or not name or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
            raise ValueError("policies.sources.name must be a safe non-empty string")
        if name in seen_names:
            raise ValueError(f"policies.sources has duplicate name {name!r}")
        seen_names.add(name)
        kind = item.get("kind")
        if kind not in ("baseline", "reranked"):
            raise ValueError("policies.sources.kind must be baseline or reranked")
        source = item.get("source")
        if source not in ("bm25", "dense", "rrf"):
            raise ValueError(f"unsupported policies.sources.source {source!r}")
        depth = item.get("depth")
        if kind == "reranked":
            if type(depth) is not int or depth <= 0:
                raise ValueError("reranked source requires positive int depth")
        elif depth is not None:
            raise ValueError("baseline source must not define depth")

    diversity = _field(p, "policies.diversity")
    if not isinstance(diversity, DictConfig):
        raise TypeError("policies.diversity must be a mapping")
    title = diversity.get("title_cap", {})
    cls = diversity.get("class_cap", {})
    mmr = diversity.get("mmr", {})
    for label, cfg_part in (("title_cap", title), ("class_cap", cls), ("mmr", mmr)):
        if not isinstance(cfg_part, DictConfig):
            raise TypeError(f"policies.diversity.{label} must be a mapping")
        enabled = cfg_part.get("enabled", False)
        if type(enabled) is not bool:
            raise TypeError(f"policies.diversity.{label}.enabled must be a bool")
    max_title = title.get("max_per_title", 1)
    if type(max_title) is not int or max_title <= 0:
        raise ValueError("title_cap.max_per_title must be a positive int")
    max_class = cls.get("max_per_class", 3)
    if type(max_class) is not int or max_class <= 0:
        raise ValueError("class_cap.max_per_class must be a positive int")
    lam = mmr.get("lambda", 0.5)
    if not _is_number(lam) or not math.isfinite(lam) or not 0 <= lam <= 1:
        raise ValueError("mmr.lambda must be finite in [0, 1]")
    restrictions = _field(p, "policies.restrictions")
    if not isinstance(restrictions, DictConfig):
        raise TypeError("policies.restrictions must be a mapping")
    rules = parse_restrictions(restrictions)
    # В сохранённой выдаче WANDS нет контекста для жёстких запретов.
    if (rules.availability_enabled or rules.forbidden_pairs_enabled
            or rules.source_item_exclusion_enabled
            or any(mode != "allow" for _, mode, _ in rules.history_rules)):
        raise ValueError("WANDS policies lack request context for active restrictions")
    if top_k > 10:
        raise ValueError("policies.top_k cannot exceed the evaluation cutoff 10")

    metrics = _section(root, "metrics")
    if int(metrics.min_label) != 2 or root.data.labels.get("Exact") != 2:
        raise ValueError("policies requires metrics.min_label=2 and Exact=2")
    protocols = _field(metrics, "metrics.protocols")
    if not isinstance(protocols, DictConfig):
        raise TypeError("metrics.protocols must be a mapping")
    if set(protocols.keys()) != {"full_catalog"}:
        raise ValueError("policies support only metrics.protocols.full_catalog")
    full = protocols.get("full_catalog")
    if not full or set(full) != {"recall", "mrr", "judged"}:
        raise ValueError(
            "policies metrics.protocols.full_catalog must be [recall, mrr, judged]"
        )
    ks = {int(k) for k in metrics.ks}
    if ks != {10}:
        raise ValueError("policies metrics.ks must be [10]")


def _validate_retailrocket(root: DictConfig) -> None:
    if "retailrocket" not in root:
        return
    for other in (
        "data",
        "retrieval",
        "metrics",
        "model",
        "search",
        "feature_experiment",
        "benchmark",
        "hybrid",
        "rerank",
        "policies",
    ):
        if other in root:
            raise ValueError(
                f"retailrocket profile is isolated and cannot contain '{other}'"
            )
    _validate_general(root)
    from src.retailrocket.io import parse_cutoff
    from src.retailrocket.io import PINNED_EVENTS_SHA256

    r = _section(root, "retailrocket")
    task = _field(r, "retailrocket.task")
    if task not in ("personal", "item"):
        raise ValueError("retailrocket.task must be 'personal' or 'item'")
    split = _field(r, "retailrocket.split")
    if split not in ("train", "validation"):
        raise ValueError("retailrocket.split must be 'train' or 'validation'")
    cutoff = _field(r, "retailrocket.cutoff_utc")
    parse_cutoff(cutoff)
    output_root = _field(r, "retailrocket.output_root")
    if type(output_root) is not str or not output_root.strip():
        raise TypeError("retailrocket.output_root must be a non-empty str")
    run_id = _field(r, "retailrocket.run_id")
    if (
        type(run_id) is not str
        or not run_id
        or run_id in (".", "..")
        or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id)
    ):
        raise ValueError("retailrocket.run_id must be a safe single path component")
    source_run_id = r.get("source_run_id")
    if source_run_id is not None and (
        type(source_run_id) is not str
        or not source_run_id
        or source_run_id in (".", "..")
        or not re.fullmatch(r"[A-Za-z0-9._-]+", source_run_id)
    ):
        raise ValueError("retailrocket.source_run_id must be a safe path component")
    data = _field(r, "retailrocket.data")
    if not isinstance(data, DictConfig):
        raise TypeError("retailrocket.data must be a mapping")
    raw_path = data.get("raw_path")
    if type(raw_path) is not str or not raw_path.strip():
        raise TypeError("retailrocket.data.raw_path must be a non-empty str")
    source_mode = data.get("source_mode")
    if source_mode not in ("pinned", "local"):
        raise ValueError("retailrocket.data.source_mode must be pinned or local")
    if source_mode == "pinned":
        sha = data.get("pinned_sha256") or PINNED_EVENTS_SHA256
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError("pinned_sha256 must be 64 lowercase hex chars")
    else:
        local_id = data.get("local_identity")
        if type(local_id) is not str or not local_id.strip():
            raise ValueError("local_identity is required for source_mode=local")

    def positive_int(name: str, *, maximum: int | None = None) -> int:
        value = _field(r, f"retailrocket.{name}")
        if type(value) is not int or value <= 0:
            raise ValueError(f"retailrocket.{name} must be a positive int")
        if maximum is not None and value > maximum:
            raise ValueError(f"retailrocket.{name} must be <= {maximum}")
        return value

    history_days = positive_int("history_days")
    positive_int("list_size", maximum=100)
    positive_int("chunk_size")
    if task == "personal":
        active_days = positive_int("active_days", maximum=history_days)
        positive_int("target_days")
    else:
        positive_int("request_hours")
        positive_int("target_hours")
        positive_int("coview_max_previous")
        positive_int("coview_window_ms")

    metrics = _field(r, "retailrocket.metrics")
    if not isinstance(metrics, DictConfig):
        raise TypeError("retailrocket.metrics must be a mapping")
    ks = metrics.get("ks")
    if not isinstance(ks, ListConfig) or len(ks) == 0:
        raise ValueError("retailrocket.metrics.ks must be a non-empty list")
    ks_set = set()
    for k in ks:
        if type(k) is not int or k <= 0:
            raise ValueError("retailrocket.metrics.ks entries must be positive ints")
        if k in ks_set:
            raise ValueError("retailrocket.metrics.ks has duplicates")
        ks_set.add(k)
    if not {10, 100}.issubset(ks_set):
        raise ValueError("retailrocket.metrics.ks must include 10 and 100")
    if type(metrics.get("min_label")) is not int or metrics.get("min_label") != 1:
        raise ValueError("retailrocket.metrics.min_label must be 1")

    sources = _field(r, "retailrocket.sources")
    if not isinstance(sources, ListConfig) or len(sources) == 0:
        raise ValueError("retailrocket.sources must be a non-empty list")
    allowed_sources = (
        {"pop", "recent_then_pop", "novel_only_pop"}
        if task == "personal"
        else {"pop", "coview_only", "coview_then_pop"}
    )
    seen = set()
    for source in sources:
        if source not in allowed_sources:
            raise ValueError(f"unsupported retailrocket source {source!r} for {task}")
        if source in seen:
            raise ValueError(f"duplicate retailrocket source {source!r}")
        seen.add(source)
    sample = _field(r, "retailrocket.sample")
    if not isinstance(sample, DictConfig):
        raise TypeError("retailrocket.sample must be a mapping")
    if type(sample.get("enabled")) is not bool:
        raise TypeError("retailrocket.sample.enabled must be a bool")
    sample_source = sample.get("source")
    expected_sample_source = "recent_then_pop" if task == "personal" else "coview_then_pop"
    if sample_source != expected_sample_source:
        raise ValueError(
            f"retailrocket.sample.source must be {expected_sample_source!r}"
        )
    if sample.enabled and sample_source not in seen:
        raise ValueError("retailrocket.sample.source must be in sources")
    for key in ("random_negatives", "rank_negatives"):
        value = sample.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"retailrocket.sample.{key} must be an int >= 0")
    sample_seed = sample.get("seed")
    if sample_seed is not None:
        if type(sample_seed) is not int:
            raise TypeError("retailrocket.sample.seed must be an int")
        if not 0 <= sample_seed < 2**64:
            raise ValueError("retailrocket.sample.seed must be an unsigned 64-bit integer")
    from src.retailrocket.prepare import task_parameters
    task_parameters(root)  # проверяем split и весь горизонт до чтения данных


def _validate_personal(root: DictConfig) -> None:
    if "personal" not in root:
        return
    if "retailrocket" in root:
        raise ValueError("personal profile cannot contain retailrocket section")
    _validate_general(root)
    from src.personal.pipeline import ALLOWED_SOURCES
    from src.retailrocket.io import parse_cutoff

    p = _section(root, "personal")
    for name in ("output_root",):
        value = _field(p, f"personal.{name}")
        if type(value) is not str or not value.strip():
            raise TypeError(f"personal.{name} must be a non-empty str")
    run_id = _field(p, "personal.run_id")
    if (
        type(run_id) is not str
        or not run_id
        or run_id in (".", "..")
        or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id)
    ):
        raise ValueError("personal.run_id must be a safe single path component")
    reuse_from = p.get("reuse_from")
    if reuse_from is not None:
        if type(reuse_from) is not str or not reuse_from.strip():
            raise TypeError("personal.reuse_from must be a non-empty str or null")
    for name in ("history_days", "list_size", "chunk_size"):
        value = _field(p, f"personal.{name}")
        if type(value) is not int or value <= 0:
            raise ValueError(f"personal.{name} must be a positive int")
    if int(p.list_size) > 100:
        raise ValueError("personal.list_size must be <= 100")
    sources = _field(p, "personal.sources")
    if not isinstance(sources, ListConfig) or len(sources) == 0:
        raise ValueError("personal.sources must be a non-empty list")
    seen = set()
    for source in sources:
        if source not in ALLOWED_SOURCES:
            raise ValueError(f"unsupported personal source {source!r}")
        if source in seen:
            raise ValueError(f"duplicate personal source {source!r}")
        seen.add(source)
    if "recent_then_pop" not in seen or "hybrid" not in seen:
        raise ValueError("personal.sources must include recent_then_pop and hybrid")
    slices = _field(p, "personal.slices")
    if not isinstance(slices, ListConfig) or len(slices) == 0:
        raise ValueError("personal.slices must be a non-empty list")
    tags = set()
    cutoffs = set()
    for item in slices:
        if not isinstance(item, DictConfig):
            raise TypeError("personal.slices entries must be mappings")
        slice_dir = item.get("slice_dir")
        if type(slice_dir) is not str or not slice_dir.strip():
            raise TypeError("personal.slices.slice_dir must be a non-empty str")
        split = item.get("split")
        if split not in ("train", "validation"):
            raise ValueError("personal.slices.split must be train or validation")
        cutoff = item.get("cutoff_utc")
        parsed = parse_cutoff(str(cutoff))
        tag = item.get("tag")
        if tag is None:
            tag = f"{str(cutoff)[:10]}_{split}"
        if (
            type(tag) is not str
            or not re.fullmatch(r"[A-Za-z0-9._-]+", tag)
            or tag.endswith(".")
            or tag.casefold() in {".candidate_parts", "metadata.json", "config.yaml"}
        ):
            raise ValueError("personal.slices.tag must be a safe path component")
        if tag.casefold() in tags:
            raise ValueError(f"duplicate personal slice tag {tag!r}")
        if (split, parsed) in cutoffs:
            raise ValueError("duplicate personal slice split/cutoff")
        tags.add(tag.casefold())
        cutoffs.add((split, parsed))
    als = _field(p, "personal.als")
    if not isinstance(als, DictConfig):
        raise TypeError("personal.als must be a mapping")
    for name in ("factors", "iterations", "random_state", "num_threads"):
        value = als.get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"personal.als.{name} must be a positive int")
    for name in ("regularization", "alpha"):
        value = als.get(name)
        if not _is_number(value) or not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"personal.als.{name} must be finite and >= 0")
    if type(als.get("use_cg")) is not bool:
        raise ValueError("personal.als.use_cg must be a bool")
    metrics = _field(p, "personal.metrics")
    if not isinstance(metrics, DictConfig):
        raise TypeError("personal.metrics must be a mapping")
    ks = metrics.get("ks")
    if not isinstance(ks, ListConfig) or len(ks) == 0:
        raise ValueError("personal.metrics.ks must be a non-empty list")
    if not {10, 100}.issubset(set(ks)):
        raise ValueError("personal.metrics.ks must include 10 and 100")
    if metrics.get("min_label") != 1:
        raise ValueError("personal.metrics.min_label must be 1")
    if "model" in p:
        if "novel_als" not in seen:
            raise ValueError("personal_v1 needs novel_als for als_unseen_rank0")
        model = p.model
        if not isinstance(model, DictConfig):
            raise TypeError("personal.model must be a mapping")
        if model.get("loss_function") != "QuerySoftMax":
            raise ValueError("personal.model.loss_function must be 'QuerySoftMax'")
        if model.get("task_type") != "CPU":
            raise ValueError("personal.model.task_type must be 'CPU'")
        for name in ("iterations", "depth", "thread_count"):
            value = model.get(name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"personal.model.{name} must be a positive int")
        lr = model.get("learning_rate")
        if not _is_number(lr) or not math.isfinite(float(lr)) or float(lr) <= 0:
            raise ValueError("personal.model.learning_rate must be finite and > 0")
        if type(model.get("random_seed")) is not int:
            raise ValueError("personal.model.random_seed must be an int")


def _validate_personal_optuna(root: DictConfig) -> None:
    if "personal_optuna" not in root:
        return
    from src.personal.optuna import validate_personal_optuna_config

    validate_personal_optuna_config(root)


def _validate_personal_api(root: DictConfig) -> None:
    if "personal_api" not in root:
        return
    from src.personal.api import validate_personal_api_config

    validate_personal_api_config(root)


def _validate_personal_analysis(root: DictConfig) -> None:
    if "personal_analysis" not in root:
        return
    from src.personal.analysis import validate_personal_analysis_config

    validate_personal_analysis_config(root)


def _validate_compare(root: DictConfig) -> None:
    if "compare" not in root:
        return
    from src.compare.pipeline import validate_compare_config

    validate_compare_config(OmegaConf.to_container(root, resolve=True))


def load_config(path: str | Path = "config.yaml") -> DictConfig:
    """Загрузить и провалидировать YAML-конфиг (используется и в тестах)."""
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"config root must be a mapping, got {type(cfg).__name__}")
    if "compare" in cfg:
        _validate_compare(cfg)
        return cfg
    if "personal_optuna" in cfg:
        _validate_personal_optuna(cfg)
        return cfg
    if "personal_analysis" in cfg:
        _validate_personal_analysis(cfg)
        return cfg
    if "personal_api" in cfg:
        _validate_personal_api(cfg)
        return cfg
    if "retailrocket" in cfg:
        _validate_retailrocket(cfg)
        return cfg
    if "personal" in cfg:
        _validate_personal(cfg)
        return cfg
    _validate_general(cfg)
    _validate_data(cfg)
    _validate_retrieval(cfg)
    _validate_search(cfg)
    _validate_metrics(cfg)
    if "model" in cfg:
        _validate_model(cfg)
    _validate_feature_experiment(cfg)
    _validate_benchmark(cfg)
    _validate_hybrid(cfg)
    _validate_rerank(cfg)
    _validate_policies(cfg)
    return cfg


def prepare_dataset(cfg: DictConfig) -> PreparedDataset:
    """Провалидировать и подготовить данные поддерживаемых адаптеров."""
    seed = cfg.general.seed
    debug = cfg.general.debug
    data_cfg = cfg.data
    adapter = data_cfg.adapter
    task = data_cfg.task

    labels = {str(name): data_cfg.labels[name] for name in data_cfg.labels}
    if adapter == "wands":
        if task != "search":
            raise NotImplementedError(
                f"adapter/task combination {adapter!r}/{task!r} is not implemented"
            )
        if labels != WANDS_LABELS:
            raise ValueError(
                f"wands labels must match WANDS_LABELS {WANDS_LABELS}, got {labels}"
            )
        raw_dir = Path(data_cfg.raw_dir)
        processed_dir = Path(data_cfg.processed_dir)
        source_mode = data_cfg.get("source_mode", "pinned")
        dataset = build_wands_dataset(
            raw_dir, labels=labels, source_mode=source_mode
        )
        splits = load_or_create_wands_splits(
            dataset,
            cfg=cfg,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            source_mode=source_mode,
        )
        if debug:
            splits = select_debug_groups(
                dataset.requests,
                splits,
                seed=seed,
                debug_fraction=data_cfg.split.debug_fraction,
                group_column="query_text",
            )
        judgments = attach_split(dataset.judgments, splits)
        return PreparedDataset(
            adapter=adapter,
            task=task,
            dataset=dataset,
            request_splits=splits,
            candidates=None,
            judgments=judgments,
            debug=bool(debug),
            split_seed=int(seed),
            split_id=splits_checksum(splits),
            source_mode=str(source_mode),
            raw_fingerprint=_raw_fingerprint(raw_dir),
            split_fractions=_split_fractions(cfg),
            debug_fraction=float(data_cfg.split.debug_fraction),
        )

    if adapter != "synthetic" or task != "search":
        raise NotImplementedError(
            f"adapter/task combination {adapter!r}/{task!r} is not implemented"
        )
    if labels != DEFAULT_LABELS:
        raise ValueError(
            f"synthetic labels must match DEFAULT_LABELS {DEFAULT_LABELS}, got {labels}"
        )

    ds = make_synthetic_dataset(seed=seed)
    validate_dataset(
        ds.requests,
        ds.candidates,
        ds.judgments,
        allowed_labels=list(labels.values()),
        catalog=ds.catalog,
        require_query_text=True,
        require_catalog=True,
    )

    split_cfg = data_cfg.split
    request_splits = assign_splits(
        ds.requests,
        seed=seed,
        train_fraction=split_cfg.train_fraction,
        validation_fraction=split_cfg.validation_fraction,
        test_fraction=split_cfg.test_fraction,
        group_column="query_text",
        debug=debug,
        debug_fraction=split_cfg.debug_fraction,
    )
    candidates = attach_split(ds.candidates, request_splits)
    judgments = attach_split(ds.judgments, request_splits)
    return PreparedDataset(
        adapter=adapter,
        task=task,
        dataset=ds,
        request_splits=request_splits,
        candidates=candidates,
        judgments=judgments,
        debug=bool(debug),
        split_seed=int(seed),
        split_id=splits_checksum(request_splits),
        source_mode="synthetic",
        raw_fingerprint="synthetic",
        split_fractions=_split_fractions(cfg),
        debug_fraction=float(data_cfg.split.debug_fraction),
    )


def summarize_dataset(prepared: PreparedDataset) -> dict:
    """Вернуть сводку по сплитам датасета (synthetic — с диагностикой, wands — структурную)."""
    if prepared.adapter == "wands":
        summary = {}
        for name in ("train", "validation", "test"):
            req = prepared.request_splits.filter(pl.col("split") == name)
            judg = prepared.judgments.filter(pl.col("split") == name)
            summary[name] = {
                "requests": req.height,
                "judged_pairs": judg.height,
            }
        return {"adapter": "wands", "summary": summary}

    if prepared.adapter != "synthetic":
        raise NotImplementedError(f"summarize is not implemented for {prepared.adapter!r}")

    request_splits = prepared.request_splits
    candidates = prepared.candidates
    judgments = prepared.judgments
    candidate_pairs = candidates.select(["request_id", "item_id"])
    missed = judgments.filter(pl.col("label") > 0).join(
        candidate_pairs, on=["request_id", "item_id"], how="anti"
    )

    summary = {}
    for name in ("train", "validation", "test"):
        req = request_splits.filter(pl.col("split") == name)
        cand = candidates.filter(pl.col("split") == name)
        judg = judgments.filter(pl.col("split") == name)
        empty = req.join(
            cand.select("request_id").unique(), on="request_id", how="anti"
        )
        missed_split = missed.filter(pl.col("split") == name)
        summary[name] = {
            "requests": req.height,
            "candidates": cand.height,
            "judgments": judg.height,
            "empty_outputs": empty.height,
            "missed_positives": missed_split.height,
        }

    empty_ids = (
        request_splits.select("request_id")
        .join(candidates.select("request_id").unique(), on="request_id", how="anti")[
            "request_id"
        ]
        .to_list()
    )
    positives = judgments.filter(pl.col("label") > 0)
    empty_with_positive = None
    for request_id in sorted(empty_ids):
        pos_items = positives.filter(pl.col("request_id") == request_id)[
            "item_id"
        ].to_list()
        if pos_items:
            split = request_splits.filter(pl.col("request_id") == request_id)["split"][0]
            empty_with_positive = {
                "request_id": request_id,
                "split": split,
                "positive_items": sorted(pos_items),
            }
            break

    return {"summary": summary, "empty_with_positive": empty_with_positive}


def _metric_record(
    split: str, baseline: str, protocol: str, result
) -> dict:
    return {
        "split": split,
        "baseline": baseline,
        "protocol": protocol,
        "metric": result.metric,
        "k": result.k,
        "min_label": result.min_label,
        "value": result.value,
        "n_total": result.n_total,
        "n_scored": result.n_scored,
        "exclusions": result.exclusions,
        "diagnostics": result.diagnostics,
        "per_request": result.per_request,
    }


def run_synthetic(cfg: DictConfig, prepared: PreparedDataset | None = None) -> dict:
    """Обёртка: подготовить synthetic-датасет и вернуть сводку."""
    if prepared is None:
        prepared = prepare_dataset(cfg)
    return summarize_dataset(prepared)


def _check_prepared_consistency(cfg: DictConfig, prepared: PreparedDataset) -> None:
    mismatches = []
    if prepared.adapter != cfg.data.adapter:
        mismatches.append("adapter")
    if prepared.task != cfg.data.task:
        mismatches.append("task")
    if bool(prepared.debug) != bool(cfg.general.debug):
        mismatches.append("debug")
    if int(prepared.split_seed) != int(cfg.general.seed):
        mismatches.append("split_seed")
    if prepared.split_id != splits_checksum(prepared.request_splits):
        mismatches.append("split_id")

    current_mode = (
        cfg.data.get("source_mode", "pinned")
        if cfg.data.adapter == "wands"
        else "synthetic"
    )
    if prepared.source_mode != current_mode:
        mismatches.append("source_mode")
    current_fingerprint = (
        _raw_fingerprint(Path(cfg.data.raw_dir))
        if cfg.data.adapter == "wands"
        else "synthetic"
    )
    if prepared.raw_fingerprint != current_fingerprint:
        mismatches.append("raw_fingerprint")
    if prepared.split_fractions != _split_fractions(cfg):
        mismatches.append("split_fractions")
    if float(prepared.debug_fraction) != float(cfg.data.split.debug_fraction):
        mismatches.append("debug_fraction")

    if mismatches:
        raise ValueError(
            "PreparedDataset не соответствует конфигу запуска: "
            + ", ".join(mismatches)
        )


def _save_wands_outputs(
    records: list[dict], output_dir: Path, metadata: dict
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_records = [
        {key: value for key, value in record.items() if key != "per_request"}
        for record in records
    ]
    (output_dir / "validation_baselines_summary.json").write_text(
        json.dumps(
            {"metadata": metadata, "records": summary_records},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    frames = []
    for record in records:
        frame = record["per_request"].with_columns(
            pl.lit(record["split"]).alias("split"),
            pl.lit(record["baseline"]).alias("baseline"),
            pl.lit(record["protocol"]).alias("protocol"),
            pl.lit(record["metric"]).alias("metric"),
            pl.lit(record["k"]).cast(pl.Int64).alias("k"),
            pl.lit(record["min_label"]).cast(pl.Int64).alias("min_label"),
        )
        frames.append(frame)
    schema = {
        "request_id": pl.String,
        "value": pl.Float64,
        "status": pl.String,
        "split": pl.String,
        "baseline": pl.String,
        "protocol": pl.String,
        "metric": pl.String,
        "k": pl.Int64,
        "min_label": pl.Int64,
    }
    per_request = (
        pl.concat(frames, how="vertical") if frames else pl.DataFrame(schema=schema)
    )
    per_request.write_parquet(
        output_dir / "validation_baselines_per_request.parquet"
    )


def run_baselines(
    cfg: DictConfig,
    prepared: PreparedDataset | None = None,
    *,
    output_dir: str | Path | None = None,
) -> list[dict]:
    """Сравнить constant/random baseline на подготовленном датасете."""
    if prepared is None:
        prepared = prepare_dataset(cfg)
    _check_prepared_consistency(cfg, prepared)
    seed = cfg.general.seed
    ks = list(cfg.metrics.ks)
    min_label = cfg.metrics.min_label
    full_names = list(cfg.metrics.protocols.get("full_catalog", []))
    judged_names = list(cfg.metrics.protocols.get("judged_pool", []))

    if prepared.adapter == "wands":
        if full_names:
            raise ValueError("full_catalog requires a candidate source")
        splits_to_eval = ("validation",)
    elif prepared.adapter == "synthetic":
        splits_to_eval = ("train", "validation", "test")
    else:
        raise NotImplementedError(f"baselines are not implemented for {prepared.adapter!r}")

    rows: list[dict] = []
    for split_name in splits_to_eval:
        ids = prepared.request_splits.filter(pl.col("split") == split_name)[
            "request_id"
        ].to_list()
        split_judgments = prepared.judgments.filter(
            pl.col("split") == split_name
        ).select(["request_id", "item_id", "label"])
        pool_keys = split_judgments.select(["request_id", "item_id"])
        if full_names:
            split_candidates = prepared.candidates.filter(
                pl.col("split") == split_name
            ).select(["request_id", "item_id", "score"])
        else:
            split_candidates = None
        for baseline_name in ("constant", "random"):
            full_preds = (
                make_baseline(baseline_name, split_candidates, seed=seed)
                if full_names
                else None
            )
            pool_preds = (
                make_baseline(baseline_name, pool_keys, seed=seed)
                if judged_names
                else None
            )
            for k in ks:
                if full_names:
                    full = evaluate_protocol(
                        "full_catalog",
                        ids,
                        full_preds,
                        split_judgments,
                        k=k,
                        min_label=min_label,
                        metrics=full_names,
                    )
                    for result in full.values():
                        rows.append(
                            _metric_record(
                                split_name, baseline_name, "full_catalog", result
                            )
                        )
                if judged_names:
                    judged = evaluate_protocol(
                        "judged_pool",
                        ids,
                        pool_preds,
                        split_judgments,
                        k=k,
                        min_label=min_label,
                        metrics=judged_names,
                    )
                    for result in judged.values():
                        rows.append(
                            _metric_record(
                                split_name, baseline_name, "judged_pool", result
                            )
                        )

    if prepared.adapter == "wands":
        if output_dir is None:
            output_dir = (
                Path("outputs/wands/debug")
                if prepared.debug
                else Path("outputs/wands")
            )
        split_counts = {
            row["split"]: int(row["len"])
            for row in prepared.request_splits.group_by("split")
            .len()
            .sort("split")
            .to_dicts()
        }
        metadata = {
            "adapter": prepared.adapter,
            "task": prepared.task,
            "debug": bool(prepared.debug),
            "split_seed": int(prepared.split_seed),
            "split_id": prepared.split_id,
            "split_counts": split_counts,
        }
        _save_wands_outputs(rows, Path(output_dir), metadata)
    return rows


def _build_comparison_table(full_results: dict, requests: pl.DataFrame, k: int) -> pl.DataFrame:
    methods = ("constant", "random", "coverage", "catboost")
    frames = []
    for method in methods:
        per_req = full_results[method]["ndcg"].per_request.select(
            ["request_id", "value", "status"]
        ).rename({"value": method, "status": f"status_{method}"})
        frames.append(per_req)
    wide = frames[0]
    for frame in frames[1:]:
        wide = wide.join(frame, on="request_id", how="inner")
    wide = wide.with_columns(
        pl.lit(k).cast(pl.Int64).alias("k"),
        (pl.col("catboost") - pl.col("coverage")).alias("delta_vs_coverage"),
    ).with_columns(
        pl.col("status_coverage").alias("status"),
        pl.when(pl.col("status_coverage") != "scored")
        .then(pl.col("status_coverage"))
        .otherwise(None)
        .alias("excluded_reason"),
        pl.when(pl.col("status_coverage") != "scored")
        .then(pl.lit("excluded"))
        .when(pl.col("delta_vs_coverage") > 1e-10)
        .then(pl.lit("improved"))
        .when(pl.col("delta_vs_coverage") < -1e-10)
        .then(pl.lit("degraded"))
        .when(pl.col("delta_vs_coverage").is_null())
        .then(pl.lit("excluded"))
        .otherwise(pl.lit("unchanged"))
        .alias("direction"),
    )
    wide = wide.join(
        requests.select(["request_id", "query_text"]),
        on="request_id",
        how="left",
    )
    return wide.select(
        [
            "k",
            "request_id",
            "query_text",
            "constant",
            "random",
            "coverage",
            "catboost",
            "delta_vs_coverage",
            "status",
            "excluded_reason",
            "direction",
        ]
    )


def run_ranker_experiment(cfg: DictConfig, prepared: PreparedDataset) -> dict:
    from src.ranking import (
        fit_catboost_ranker,
        predict_ranker,
        prepare_training_set,
    )
    """Обучить CatBoostRanker на train и сравнить методы на validation."""
    _check_prepared_consistency(cfg, prepared)
    if prepared.adapter != "wands":
        raise NotImplementedError(
            f"ranker experiment is not implemented for {prepared.adapter!r}"
        )
    if "model" not in cfg:
        raise ValueError("model section is required for ranker experiment")
    model_cfg = cfg.model
    judged_metrics = list(cfg.metrics.protocols.get("judged_pool", []))
    if not judged_metrics:
        raise ValueError("model config requires judged_pool metrics")

    requests = prepared.dataset.requests
    catalog = prepared.dataset.catalog
    train_frame = prepared.judgments.filter(pl.col("split") == "train")
    val_frame = prepared.judgments.filter(pl.col("split") == "validation")
    train_keys = train_frame.select(["request_id", "item_id"])
    val_keys = val_frame.select(["request_id", "item_id"])
    train_judgments = train_frame.select(["request_id", "item_id", "label"])
    val_judgments = val_frame.select(["request_id", "item_id", "label"])

    train_features = build_features(train_keys, requests, catalog)
    val_features = build_features(val_keys, requests, catalog)

    training_set = prepare_training_set(
        train_features,
        train_judgments,
        feature_names=FEATURE_COLUMNS,
        drop_constant_groups=bool(model_cfg.drop_constant_train_groups),
    )
    model = fit_catboost_ranker(training_set, model_cfg)
    catboost_preds = predict_ranker(model, val_features, FEATURE_COLUMNS)

    pool_keys = val_judgments.select(["request_id", "item_id"])
    predictions_by_method = {
        "constant": make_baseline("constant", pool_keys, seed=cfg.general.seed),
        "random": make_baseline("random", pool_keys, seed=cfg.general.seed),
        "coverage": make_baseline(
            "existing", val_features, score_col="query_coverage"
        ),
        "catboost": catboost_preds,
    }

    val_ids = prepared.request_splits.filter(pl.col("split") == "validation")[
        "request_id"
    ].to_list()
    distinct_ids = sorted(
        val_judgments.group_by("request_id")
        .agg(pl.col("label").n_unique().alias("n_grades"))
        .filter(pl.col("n_grades") > 1)["request_id"]
        .to_list()
    )
    ks = list(cfg.metrics.ks)
    min_label = cfg.metrics.min_label

    summary_records: list[dict] = []
    per_request_frames: list[pl.DataFrame] = []
    for k in ks:
        full_results = {}
        for method, preds in predictions_by_method.items():
            result = evaluate_protocol(
                "judged_pool",
                val_ids,
                preds,
                val_judgments,
                k=k,
                min_label=min_label,
                metrics=judged_metrics,
            )
            full_results[method] = result
            for metric_res in result.values():
                summary_records.append(
                    {
                        "slice": "validation_full",
                        "method": method,
                        "protocol": "judged_pool",
                        "metric": metric_res.metric,
                        "k": metric_res.k,
                        "min_label": metric_res.min_label,
                        "value": metric_res.value,
                        "n_total": metric_res.n_total,
                        "n_scored": metric_res.n_scored,
                        "exclusions": metric_res.exclusions,
                        "diagnostics": metric_res.diagnostics,
                    }
                )
        for method, preds in predictions_by_method.items():
            subset = preds.filter(pl.col("request_id").is_in(distinct_ids))
            result = evaluate_protocol(
                "judged_pool",
                distinct_ids,
                subset,
                val_judgments,
                k=k,
                min_label=min_label,
                metrics=judged_metrics,
            )
            for metric_res in result.values():
                summary_records.append(
                    {
                        "slice": "validation_distinct_grades",
                        "method": method,
                        "protocol": "judged_pool",
                        "metric": metric_res.metric,
                        "k": metric_res.k,
                        "min_label": metric_res.min_label,
                        "value": metric_res.value,
                        "n_total": metric_res.n_total,
                        "n_scored": metric_res.n_scored,
                        "exclusions": metric_res.exclusions,
                        "diagnostics": metric_res.diagnostics,
                    }
                )

        if "ndcg" in judged_metrics:
            per_request_frames.append(
                _build_comparison_table(full_results, requests, k)
            )

    if per_request_frames:
        per_request = pl.concat(per_request_frames, how="vertical")
    else:
        per_request = pl.DataFrame(
            schema={
                "k": pl.Int64,
                "request_id": pl.String,
                "query_text": pl.String,
                "constant": pl.Float64,
                "random": pl.Float64,
                "coverage": pl.Float64,
                "catboost": pl.Float64,
                "delta_vs_coverage": pl.Float64,
                "status": pl.String,
                "excluded_reason": pl.String,
                "direction": pl.String,
            }
        )

    comparison = {}
    for k in ks:
        sub = per_request.filter(pl.col("k") == k)
        counts = {
            row["direction"]: int(row["len"])
            for row in sub.group_by("direction").len().to_dicts()
        }
        comparison[str(k)] = {
            "improved": counts.get("improved", 0),
            "unchanged": counts.get("unchanged", 0),
            "degraded": counts.get("degraded", 0),
            "excluded": counts.get("excluded", 0),
            "threshold": 1e-10,
        }

    training_stats = {
        "train_feature_rows": train_features.height,
        "rows_before": training_set.rows_before,
        "rows_after": training_set.rows_after,
        "groups_before": training_set.groups_before,
        "groups_after": training_set.groups_after,
        "dropped_groups": training_set.groups_before - training_set.groups_after,
        "validation_rows": val_features.height,
        "validation_groups": len(val_ids),
        "distinct_grade_validation_queries": len(distinct_ids),
        "feature_names": list(training_set.feature_names),
    }
    metadata = {
        "adapter": prepared.adapter,
        "task": prepared.task,
        "debug": bool(prepared.debug),
        "split_seed": int(prepared.split_seed),
        "split_id": prepared.split_id,
        "model_name": str(model_cfg.name),
        "loss_function": str(model_cfg.loss_function),
        "random_seed": int(model_cfg.random_seed),
        "tokenization_scheme": TOKENIZATION_SCHEME,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
    }
    return {
        "model": model,
        "feature_names": list(FEATURE_COLUMNS),
        "training_stats": training_stats,
        "summary_records": summary_records,
        "per_request": per_request,
        "comparison": comparison,
        "metadata": metadata,
        "predictions": catboost_preds,
        "val_features": val_features,
        "val_ids": val_ids,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ranking pipeline entry point")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--stage",
        choices=[
            "generate",
            "prepare",
            "retrieve",
            "fusion",
            "score",
            "rank",
            "rerank",
            "apply",
            "sample",
            "evaluate",
            "als",
            "features",
            "compare",
            "optuna",
            "analyze",
            "serve",
            "all",
        ],
        default="all",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    """Прочитать конфиг, провалидировать, установить seed и напечатать сводки."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.debug:
        cfg.general.debug = True
    seed = cfg.general.seed
    debug = cfg.general.debug

    seed_everything(seed)

    print(f"Python version: {sys.version}")
    print(f"seed={seed}")
    print(f"debug={debug}")

    if "personal_api" in cfg:
        from src.personal.api import serve_personal_api

        if args.stage != "serve":
            raise ValueError("personal_api profile supports only --stage serve")
        serve_personal_api(cfg)
        return

    if "personal_analysis" in cfg:
        from src.personal.analysis import run_personal_analysis

        if args.stage != "analyze":
            raise ValueError("personal_analysis profile supports only --stage analyze")
        info = run_personal_analysis(cfg, stage=args.stage)
        print(
            f"personal_analysis stage={args.stage} output={info['output_dir']} "
            f"shap={info['summary']['shap_status']} "
            f"inference={info['summary']['inference_status']}"
        )
        return

    if "personal_optuna" in cfg:
        from src.personal.optuna import run_personal_optuna

        if args.stage != "optuna":
            raise ValueError("personal_optuna profile supports only --stage optuna")
        info = run_personal_optuna(cfg, stage=args.stage)
        print(
            f"personal_optuna stage={args.stage} output={info['output_dir']} "
            f"best={info['summary']['best_objective']:.6f} "
            f"baseline={info['summary']['baseline_objective']:.6f} "
            f"params={info['summary']['best_params']}"
        )
        return

    if "compare" in cfg:
        from src.compare.pipeline import run_compare

        if args.stage != "compare":
            raise ValueError("compare profile supports only --stage compare")
        info = run_compare(cfg, stage=args.stage)
        print(
            f"compare stage={args.stage} output={info['output_dir']} "
            f"rows={info['rows']} comparisons={info['comparisons']} "
            f"test_used={info['manifest'].get('test_used')}"
        )
        return

    if "personal" in cfg:
        from src.personal.pipeline import PERSONAL_STAGES, run_personal

        if args.stage not in PERSONAL_STAGES:
            raise ValueError(
                f"personal supports --stage {'/'.join(PERSONAL_STAGES)}"
            )
        info = run_personal(cfg, stage=args.stage)
        meta = info["metadata"]
        print(
            f"personal stage={args.stage} output={info['output_dir']} "
            f"test_used={meta.get('test_used')}"
        )
        for key, value in meta.get("timings", {}).items():
            if isinstance(value, (int, float)):
                print(f"  {key}={value:.3f}")
        return

    if "retailrocket" in cfg:
        from src.retailrocket.pipeline import run_retailrocket

        if args.stage not in ("prepare", "retrieve", "evaluate", "sample", "all"):
            raise ValueError(
                "retailrocket supports --stage prepare/retrieve/evaluate/sample/all"
            )
        rr_info = run_retailrocket(cfg, stage=args.stage)
        meta = rr_info["metadata"]
        print(
            f"retailrocket stage={args.stage} output={rr_info['output_dir']} "
            f"task={meta.get('task')} cutoff={meta.get('cutoff_utc')} "
            f"split={meta.get('split')} test_used={meta.get('test_used')}"
        )
        for key, value in meta.get("timings", {}).items():
            if isinstance(value, (int, float)):
                print(f"  {key}={value:.3f}")
        for source, row in (rr_info.get("summary") or {}).items():
            print(
                f"  {source} | n={row.get('n_scored')}/{row.get('n_requests')} | "
                f"R@10={row.get('recall_10')} R@100={row.get('recall_100')} "
                f"MRR@10={row.get('mrr_10')}"
            )
        return

    if "benchmark" in cfg:
        from src.benchmark.pipeline import run_benchmark

        if args.stage == "evaluate":
            bench_info = run_benchmark(cfg, None, stage="evaluate")
        elif args.stage == "all":
            prepared = prepare_dataset(cfg)
            bench_info = run_benchmark(cfg, prepared, stage="all")
        else:
            raise ValueError(
                "benchmark supports only --stage all or --stage evaluate"
            )
        print(
            f"benchmark stage={args.stage} output={bench_info['output_dir']}"
        )
        print(f"selection: {bench_info.get('selection')}")
        print("oof summary:")
        for row in bench_info["records"]:
            value = "null" if row["value"] is None else f"{row['value']:.8f}"
            print(
                f"  {row['protocol']} | {row['method']} | "
                f"{row['metric']}@{row['k']} | value={value} | "
                f"n_scored={row['n_scored']}/{row['n_total']}"
            )
        print(f"bootstrap comparisons: {len(bench_info['bootstrap'])}")
        validation = bench_info.get("validation") or {}
        if validation.get("records"):
            print("validation (previously used slice):")
            for row in validation["records"]:
                value = (
                    "null" if row["value"] is None else f"{row['value']:.8f}"
                )
                print(
                    f"  {row['protocol']} | {row['method']} | "
                    f"{row['metric']}@{row['k']} | value={value} | "
                    f"n_scored={row['n_scored']}/{row['n_total']}"
                )
        return

    if "hybrid" in cfg:
        from src.hybrid import run_hybrid

        if not isinstance(args.stage, str) or args.stage not in (
            "generate",
            "retrieve",
            "fusion",
            "evaluate",
            "all",
        ):
            raise ValueError(
                "hybrid supports --stage generate/retrieve/fusion/evaluate/all"
            )
        prepared = (
            prepare_dataset(cfg) if args.stage in ("generate", "all") else None
        )
        hybrid_info = run_hybrid(cfg, prepared, stage=args.stage)
        print(f"hybrid stage={args.stage} output={hybrid_info['output_dir']}")
        meta = hybrid_info["metadata"]
        timings = meta.get("timings", {})
        for key in (
            "inputs_sec",
            "generate_sec",
            "bm25_build_index_sec",
            "dense_build_index_sec",
            "bm25_retrieve_sec",
            "dense_retrieve_sec",
            "fusion_sec",
            "evaluate_sec",
        ):
            if key in timings and timings[key] is not None:
                print(f"  {key}={timings[key]:.3f}")
        if hybrid_info.get("train_records"):
            print("train full_catalog:")
            for row in hybrid_info["train_records"]:
                value = "null" if row["value"] is None else f"{row['value']:.8f}"
                print(
                    f"  {row['method']} | {row['metric']}@{row['k']} | "
                    f"value={value} | n_scored={row['n_scored']}/{row['n_total']}"
                )
        if hybrid_info.get("validation_records"):
            print("validation (previously used slice):")
            for row in hybrid_info["validation_records"]:
                value = "null" if row["value"] is None else f"{row['value']:.8f}"
                print(
                    f"  {row['method']} | {row['metric']}@{row['k']} | "
                    f"value={value} | n_scored={row['n_scored']}/{row['n_total']}"
                )
        return

    if "policies" in cfg:
        from src.policies.pipeline import run_policies

        if args.stage not in ("apply", "evaluate", "all"):
            raise ValueError("policies supports --stage apply/evaluate/all")
        policy_info = run_policies(cfg, stage=args.stage)
        print(f"policies stage={args.stage} output={policy_info['output_dir']}")
        timings = policy_info["metadata"].get("timings", {})
        for key in (
            "inputs_sec",
            "vectors_load_sec",
            "apply_sec",
            "evaluate_sec",
            "evaluate_vectors_load_sec",
            "all_total_sec",
        ):
            if key in timings and timings[key] is not None:
                print(f"  {key}={timings[key]:.3f}")
        if policy_info.get("summary"):
            rows = policy_info["summary"]
            if isinstance(rows, dict):
                row_items = rows.items()
            else:
                row_items = (
                    (f"{row.get('split')}|{row.get('source')}|{row.get('policy')}", row)
                    for row in rows
                )
            for key, row in row_items:
                def _fmt(value):
                    return "null" if value is None else (
                        f"{value:.6f}" if isinstance(value, float) else str(value)
                    )

                print(
                    f"  {key} | recall@10={_fmt(row.get('recall_10'))} "
                    f"mrr@10={_fmt(row.get('mrr_10'))} "
                    f"judged@10={_fmt(row.get('judged_10'))} "
                    f"ild@10={_fmt(row.get('ild_10'))} "
                    f"repeats={row.get('repeated_title_queries')} "
                    f"relaxed_q={row.get('relaxed_queries')} "
                    f"relaxed_slots={row.get('relaxed_slots')} "
                    f"underfilled={row.get('underfilled')} "
                    f"missing_class_share={_fmt(row.get('missing_class_share'))}"
                )
        return

    if "rerank" in cfg:
        from src.rerank.pipeline import run_rerank

        if args.stage not in ("score", "rerank", "evaluate", "all"):
            raise ValueError(
                "rerank supports --stage score/rerank/evaluate/all"
            )
        rerank_info = run_rerank(cfg, stage=args.stage)
        print(f"rerank stage={args.stage} output={rerank_info['output_dir']}")
        meta = rerank_info["metadata"]
        timings = meta.get("timings", {})
        for key in (
            "score_sec",
            "rerank_sec",
            "evaluate_sec",
            "all_total_sec",
        ):
            if key in timings and timings[key] is not None:
                print(f"  {key}={timings[key]:.3f}")
        for title, key in (
            ("full_catalog", "full_catalog_records"),
            ("judged_pool", "judged_pool_records"),
        ):
            if rerank_info.get(key):
                print(f"{title}:")
                for row in rerank_info[key]:
                    value = "null" if row["value"] is None else f"{row['value']:.8f}"
                    print(
                        f"  {row['split']} | {row['method']} | "
                        f"{row['metric']}@{row['k']} | value={value} | "
                        f"n_scored={row['n_scored']}/{row['n_total']}"
                    )
        return

    if "feature_experiment" in cfg:
        from src.experiments import run_feature_experiment

        if args.stage == "rank":
            exp_info = run_feature_experiment(cfg, None, stage="rank")
        elif args.stage == "all":
            prepared = prepare_dataset(cfg)
            exp_info = run_feature_experiment(cfg, prepared, stage="all")
        else:
            raise ValueError(
                "feature_experiment supports only --stage all or --stage rank"
            )
        print(
            f"feature experiment stage={args.stage} output={exp_info['output_dir']}"
        )
        print(f"matrix_sizes: {exp_info['metadata'].get('matrix_sizes')}")
        for version in cfg.feature_experiment.versions:
            stats = exp_info["metadata"].get("training_stats", {}).get(version, {})
            print(
                f"  {version}: features={stats.get('feature_names')} "
                f"train_rows={stats.get('rows_after')} "
                f"train_groups={stats.get('groups_after')}"
            )
        print("feature comparison:")
        for row in exp_info["records"]:
            value = "null" if row["value"] is None else f"{row['value']:.8f}"
            print(
                f"  {row['protocol']} | {row['method']} | "
                f"{row['metric']}@{row['k']} | value={value} | "
                f"n_scored={row['n_scored']}/{row['n_total']}"
            )
        print("differences v2 vs v1:")
        for key, counts in exp_info["differences"].items():
            print(f"  {key}: {counts}")
        return

    if "search" in cfg:
        from src.search import run_search

        if args.stage == "rank":
            search_info = run_search(cfg, None, stage="rank")
        else:
            prepared = prepare_dataset(cfg)
            search_info = run_search(cfg, prepared, stage=args.stage)
        print(f"search stage={args.stage} output={search_info['output_dir']}")
        if "retrieve" in search_info:
            meta = search_info["retrieve"]["metadata"]
            timings = meta["timings"]
            print(
                f"  retrieve: requests={meta['requests_rows']} "
                f"candidates={meta['candidates_rows']} "
                f"requests_with_candidates={meta['candidates_requests']} "
                f"build_index_sec={timings['build_index_sec']:.3f} "
                f"retrieve_sec={timings['retrieve_sec']:.3f}"
            )
        if "rank" in search_info:
            meta = search_info["rank"]["metadata"]
            timings = meta["timings"]
            print(
                f"  rank: predictions={meta['predictions_rows']} "
                f"rank_sec={timings['rank_sec']:.3f} "
                f"top_k={cfg.search.top_k}"
            )
        if "evaluate" in search_info:
            evaluation = search_info["evaluate"]
            print("  judged_pool:")
            for row in evaluation["judged_pool"]:
                value = "null" if row["value"] is None else f"{row['value']:.8f}"
                print(
                    f"    {row['method']} | {row['metric']}@{row['k']} | "
                    f"value={value} | n_scored={row['n_scored']}/{row['n_total']}"
                )
            print("  full_catalog:")
            for row in evaluation["full_catalog"]:
                value = "null" if row["value"] is None else f"{row['value']:.8f}"
                print(
                    f"    {row['method']} | {row['metric']}@{row['k']} | "
                    f"value={value} | n_scored={row['n_scored']}/{row['n_total']}"
                )
            if evaluation.get("recall_analysis"):
                print(f"  recall_analysis: {evaluation['recall_analysis']}")
        return

    prepared = prepare_dataset(cfg)
    result = summarize_dataset(prepared)
    if prepared.adapter == "synthetic":
        print("synthetic split summary:")
        for name, counts in result["summary"].items():
            print(
                f"  {name}: requests={counts['requests']} "
                f"candidates={counts['candidates']} judgments={counts['judgments']} "
                f"empty_outputs={counts['empty_outputs']} "
                f"missed_positives={counts['missed_positives']}"
            )
        example = result["empty_with_positive"]
        if example is not None:
            print(
                "example empty output with positive judgment: "
                f"request_id={example['request_id']} split={example['split']} "
                f"positive_items={example['positive_items']}"
            )
    else:
        print("wands split summary:")
        for name, counts in result["summary"].items():
            print(
                f"  {name}: requests={counts['requests']} "
                f"judged_pairs={counts['judged_pairs']}"
            )

    if "model" in cfg:
        experiment = run_ranker_experiment(cfg, prepared)
        stats = experiment["training_stats"]
        print("ranker training summary:")
        print(
            f"  train feature rows={stats['train_feature_rows']} "
            f"rows={stats['rows_before']}->{stats['rows_after']} "
            f"groups={stats['groups_before']}->{stats['groups_after']} "
            f"dropped_groups={stats['dropped_groups']}"
        )
        print(
            f"  validation rows={stats['validation_rows']} "
            f"groups={stats['validation_groups']} "
            f"distinct_grades={stats['distinct_grade_validation_queries']}"
        )
        print("ranker summary:")
        for row in experiment["summary_records"]:
            value = "null" if row["value"] is None else f"{row['value']:.8f}"
            print(
                f"  {row['slice']} | {row['method']} | "
                f"{row['metric']}@{row['k']} | value={value} | "
                f"n_scored={row['n_scored']}/{row['n_total']}"
            )
        print("catboost vs coverage:")
        for k, counts in experiment["comparison"].items():
            print(
                f"  k={k}: improved={counts['improved']} "
                f"unchanged={counts['unchanged']} degraded={counts['degraded']} "
                f"(threshold={counts['threshold']})"
            )
        run_dir = (
            Path("outputs/wands/ranker/debug")
            if prepared.debug
            else Path("outputs/wands/ranker/full")
        )
        from src.ranking import save_ranker_run

        save_ranker_run(experiment, cfg, run_dir)
        print(f"ranker artifacts saved: {run_dir}")
    else:
        print("baseline summary:")
        for row in run_baselines(cfg, prepared):
            value = "null" if row["value"] is None else f"{row['value']:.4f}"
            print(
                f"  {row['split']} | {row['baseline']} | {row['protocol']} | "
                f"{row['metric']}@{row['k']} | min_label={row['min_label']} | "
                f"value={value} | n_scored={row['n_scored']}/{row['n_total']} | "
                f"exclusions={row['exclusions']}"
            )


if __name__ == "__main__":
    main()
