"""Финальный анализ 14: расширенные метрики, SHAP, ошибки и проверка инференса."""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from src.compare.pipeline import _personal_wide
from src.compare.reader import (
    InputCache,
    PERSONAL_TRAIN_DATES,
    load_personal_run,
    sha256_file,
)
from src.data.contracts import ITEM_ID, LABEL, REQUEST_ID
from src.personal.extended_metrics import (
    extended_metrics,
    paired_bootstrap_metric,
)
from src.personal.features import PERSONAL_FEATURE_COLUMNS, PERSONAL_SCHEMA_VERSION
from src.personal.inference import PersonalInferencePack
from src.personal.pipeline import _code_version
from src.ranking import load_ranker_run

ALLOWED_SOURCES = {
    "pop", "recent_then_pop", "novel_only_pop", "als",
    "hybrid", "novel_als", "hybrid_ranked",
}


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": __import__("platform").python_version()}
    for name in ("numpy", "polars", "catboost", "scipy", "implicit", "shap"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def validate_personal_analysis_config(root) -> dict:
    data = root if isinstance(root, dict) else OmegaConf.to_container(root, resolve=True)
    _require("personal_analysis" in data, "missing personal_analysis section")
    for other in ("retailrocket", "personal", "personal_optuna", "compare",
                  "data", "retrieval", "metrics", "model", "search",
                  "feature_experiment", "benchmark", "hybrid", "rerank", "policies"):
        _require(other not in data, f"personal_analysis cannot contain '{other}'")
    general = data.get("general")
    _require(isinstance(general, dict), "general section required")
    _require(type(general.get("seed")) is int and 0 <= general["seed"] < 2**32,
             "general.seed invalid")
    _require(type(general.get("debug")) is bool, "general.debug must be bool")
    pa = data.get("personal_analysis")
    _require(hasattr(pa, "get"), "personal_analysis must be a mapping")
    for name in ("output_root", "personal_run"):
        value = pa.get(name)
        _require(isinstance(value, str) and value.strip(), f"personal_analysis.{name} invalid")
    run_id = pa.get("run_id")
    _require(isinstance(run_id, str) and bool(run_id) and run_id not in (".", "..")
             and re.fullmatch(r"[A-Za-z0-9._-]+", run_id),
             "personal_analysis.run_id invalid")
    dates = pa.get("dates")
    _require(isinstance(dates, list) and bool(dates)
             and all(isinstance(d, str) and d in PERSONAL_TRAIN_DATES for d in dates)
             and len(set(dates)) == len(dates),
             "personal_analysis.dates must be unique train dates")
    sources = pa.get("sources")
    _require(isinstance(sources, list) and bool(sources)
             and all(isinstance(s, str) and s in ALLOWED_SOURCES for s in sources)
             and len(set(sources)) == len(sources),
             "personal_analysis.sources invalid")
    metrics = pa.get("metrics")
    _require(isinstance(metrics, dict), "personal_analysis.metrics required")
    ks = metrics.get("ks")
    _require(isinstance(ks, list) and len(ks) == 2
             and ks[0] < ks[1] and all(type(k) is int and k > 0 for k in ks),
             "personal_analysis.metrics.ks invalid")
    for key, default in (("precision_k", 10), ("map_k", 100)):
        val = metrics.get(key, default)
        _require(type(val) is int and val > 0, f"metrics.{key} invalid")
    shap_cfg = pa.get("shap")
    _require(isinstance(shap_cfg, dict), "personal_analysis.shap required")
    sample = shap_cfg.get("sample_requests")
    _require(type(sample) is int and sample > 0, "shap.sample_requests invalid")
    _require(type(shap_cfg.get("seed", general["seed"])) is int, "shap.seed invalid")
    infer_cfg = pa.get("inference_check")
    _require(isinstance(infer_cfg, dict), "personal_analysis.inference_check required")
    isample = infer_cfg.get("sample_requests")
    _require(type(isample) is int and isample > 0, "inference_check.sample_requests invalid")
    return {
        "general": {"seed": int(general["seed"]), "debug": bool(general["debug"])},
        "output_root": str(pa["output_root"]),
        "run_id": str(run_id),
        "personal_run": str(pa["personal_run"]),
        "dates": list(dates),
        "sources": list(sources),
        "metrics": {
            "ks": [int(k) for k in ks],
            "min_label": int(metrics.get("min_label", 1)),
            "precision_k": int(metrics.get("precision_k", 10)),
            "map_k": int(metrics.get("map_k", 100)),
        },
        "shap": {
            "sample_requests": int(sample),
            "seed": int(shap_cfg.get("seed", general["seed"])),
        },
        "inference_check": {"sample_requests": int(isample)},
    }


def _load_candidates(
    run, date: str, source: str, request_ids: list[str]
) -> pl.DataFrame:
    tag = run.tag_for(date, "train")
    folder = run.run_dir / tag
    ids = list(request_ids)
    if source == "hybrid_ranked":
        path = folder / "ranked_candidates.parquet"
        _require(path.is_file(), f"{tag}: missing ranked candidates")
        frame = pl.scan_parquet(path).filter(
            pl.col(REQUEST_ID).is_in(ids)
        ).select([REQUEST_ID, ITEM_ID, pl.col("final_rank").cast(pl.Int64)])
    else:
        path = folder / "candidates.parquet"
        _require(path.is_file(), f"{tag}: missing candidates")
        frame = pl.scan_parquet(path).filter(
            (pl.col("source") == source) & pl.col(REQUEST_ID).is_in(ids)
        ).select([REQUEST_ID, ITEM_ID, pl.col("final_rank").cast(pl.Int64)])
    return frame.collect().sort([REQUEST_ID, "final_rank"])


def _summary_metrics(run, date: str, source: str) -> dict:
    tag = run.tag_for(date, "train")
    summary = run.summaries[tag]
    m = summary.get("sources", {}).get(source)
    if m is None:
        return {}
    return {
        k: m.get(k) for k in (
            "n_requests", "n_scored", "n_targets", "n_unreachable",
            "n_hit10", "n_hit100", "recall_10", "recall_100", "mrr_10",
            "target_share", "n_underfilled", "catalog_coverage",
            "backfill_share", "groups_nonconstant", "positive_pairs", "protocol",
        ) if k in m
    }


def _paired_extended(left: pl.DataFrame, right: pl.DataFrame, metrics: list[str]) -> dict:
    out = {}
    joined = left.join(right, on=REQUEST_ID, how="inner", suffix="_r")
    for name in metrics:
        lcol, rcol = name, f"{name}_r"
        lstat, rstat = f"status_{name}", f"status_{name}_r"
        if lcol not in joined.columns or rcol not in joined.columns:
            continue
        sel = joined.filter(
            (pl.col(lstat) == "scored") & (pl.col(rstat) == "scored")
        ).sort(REQUEST_ID)
        if sel.height == 0:
            out[name] = paired_bootstrap_metric(
                np.empty(0), np.empty(0), n_boot=10000, seed=42
            )
            continue
        out[name] = paired_bootstrap_metric(
            sel[lcol].to_numpy(), sel[rcol].to_numpy(), n_boot=10000, seed=42
        )
    return out


def _shap_for_run(run, dates: list[str], cfg) -> tuple[dict, dict]:
    import shap

    sample = cfg["shap"]["sample_requests"]
    seed = cfg["shap"]["seed"]
    result = {}
    sample_rows = []
    for date in dates:
        tag = run.tag_for(date, "train")
        ranker_dir = run.run_dir / tag / "ranker"
        features_path = run.run_dir / tag / "features.parquet"
        if not (ranker_dir / "model.cbm").is_file() or not features_path.is_file():
            result[date] = {"status": "missing_ranker_or_features"}
            continue
        requests = pl.read_parquet(
            Path(str(run.slices[tag]["slice_dir"]).replace("\\", "/"))
            / "requests.parquet",
            columns=[REQUEST_ID],
        )[REQUEST_ID].to_list()
        ids = sorted(requests)
        rng = np.random.default_rng(seed)
        chosen = sorted(
            str(x) for x in rng.choice(
                len(ids), size=min(sample, len(ids)), replace=False
            ) for x in [ids[int(x)]]
        )
        features = (
            pl.scan_parquet(features_path)
            .filter(pl.col(REQUEST_ID).is_in(chosen))
            .select([REQUEST_ID, ITEM_ID, *PERSONAL_FEATURE_COLUMNS])
            .collect()
            .sort([REQUEST_ID, "hybrid_rank"])
        )
        if features.height == 0:
            result[date] = {"status": "empty_sample"}
            continue
        ranker = load_ranker_run(ranker_dir)
        _require(ranker.feature_schema_version == PERSONAL_SCHEMA_VERSION,
                 "SHAP ranker schema mismatch")
        X = features.select(list(PERSONAL_FEATURE_COLUMNS)).to_numpy().astype(np.float64)
        explainer = shap.TreeExplainer(ranker.model)
        values = explainer.shap_values(X)
        if isinstance(values, list):
            values = values[0]
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 3:
            values = values.mean(axis=-1)
        if values.shape != X.shape:
            values = values.reshape(X.shape)
        mean_abs = np.abs(values).mean(axis=0)
        mean_signed = values.mean(axis=0)
        order = np.argsort(-mean_abs)
        result[date] = {
            "status": "ok",
            "sample_requests": len(chosen),
            "rows": int(features.height),
            "explainer": "shap.TreeExplainer",
            "model": str(ranker_dir / "model.cbm"),
            "feature_names": list(PERSONAL_FEATURE_COLUMNS),
            "mean_abs_shap": {
                name: float(mean_abs[i])
                for i, name in enumerate(PERSONAL_FEATURE_COLUMNS)
            },
            "mean_signed_shap": {
                name: float(mean_signed[i])
                for i, name in enumerate(PERSONAL_FEATURE_COLUMNS)
            },
            "top_features": [
                {"feature": PERSONAL_FEATURE_COLUMNS[int(i)],
                 "mean_abs_shap": float(mean_abs[int(i)])}
                for i in order
            ],
        }
        if len(sample_rows) < 2000:
            for idx in range(min(2000 - len(sample_rows), features.height)):
                row = {
                    REQUEST_ID: features[REQUEST_ID][idx],
                    ITEM_ID: features[ITEM_ID][idx],
                    "date": date,
                }
                for j, name in enumerate(PERSONAL_FEATURE_COLUMNS):
                    row[f"shap_{name}"] = float(values[idx, j])
                sample_rows.append(row)
    return result, {"rows": sample_rows}


def _inference_check(run, dates: list[str], cfg) -> dict:
    checked = []
    for date in reversed(dates):
        try:
            tag = run.tag_for(date, "train")
        except Exception:
            continue
        if not (run.run_dir / tag / "ranker" / "model.cbm").is_file():
            continue
        requests = pl.read_parquet(
            Path(str(run.slices[tag]["slice_dir"]).replace("\\", "/"))
            / "requests.parquet",
            columns=[REQUEST_ID],
        )[REQUEST_ID].to_list()
        ids = sorted(str(x) for x in requests)
        rng = np.random.default_rng(cfg["shap"]["seed"])
        n = min(cfg["inference_check"]["sample_requests"], len(ids))
        chosen = sorted(
            str(x) for idx in rng.choice(len(ids), size=n, replace=False)
            for x in [ids[int(idx)]]
        )
        pack = PersonalInferencePack.load(run.run_dir, date=date)
        predicted = pack.predict_slice(request_ids=chosen)
        saved = (
            pl.scan_parquet(run.run_dir / tag / "ranked_candidates.parquet")
            .filter(pl.col(REQUEST_ID).is_in(chosen))
            .select([REQUEST_ID, ITEM_ID, "final_rank", "ranker_score"])
            .collect()
            .sort([REQUEST_ID, ITEM_ID])
        )
        joined = saved.join(
            predicted.select([REQUEST_ID, ITEM_ID, "final_rank", "ranker_score"]),
            on=[REQUEST_ID, ITEM_ID], how="inner", suffix="_pred",
        )
        keys_equal = (
            saved.height == predicted.height == joined.height
            and saved.select([REQUEST_ID, ITEM_ID]).n_unique() == saved.height
        )
        ranks_equal = False
        max_score_diff = None
        if keys_equal and saved.height:
            ranks_equal = bool(
                (joined["final_rank"] == joined["final_rank_pred"]).all()
            )
            max_score_diff = float(
                (joined["ranker_score"] - joined["ranker_score_pred"]).abs().max()
            )
        checked.append({
            "date": date,
            "tag": tag,
            "sample_requests": len(chosen),
            "rows_saved": int(saved.height),
            "rows_predicted": int(predicted.height),
            "keys_equal": bool(keys_equal),
            "ranks_equal": bool(ranks_equal),
            "max_score_diff": max_score_diff,
            "manifest": pack.manifest.to_dict(),
        })
        break
    return {
        "status": "ok" if checked and checked[0]["keys_equal"] and checked[0]["ranks_equal"]
        else "failed_or_missing",
        "checks": checked,
        "judgments_not_read": True,
    }


def _render_report(payload: dict) -> str:
    lines = [
        "# Этап 14: расширенные метрики, SHAP, анализ ошибок и инференс",
        "",
        f"Вход: `{payload['personal_run']}`; даты: {', '.join(payload['dates'])}. "
        "Validation 24.08 и test не использовались; профиль по умолчанию не менялся.",
        "",
        "## Расширенные метрики",
        "",
        "| Дата | Цепочка | NDCG@10 | NDCG@100 | Precision@10 | MAP@100 | Recall@100 | MRR@10 | Coverage | Novelty | Novel share |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def f(v):
        return "—" if v is None else f"{float(v):.6f}"
    for date in sorted(payload["metrics"]):
        for source in sorted(payload["metrics"][date]):
            m = payload["metrics"][date][source]
            lines.append(
                f"| {date} | {source} | {f(m.get('ndcg_10'))} | {f(m.get('ndcg_100'))} | "
                f"{f(m.get('precision_10'))} | {f(m.get('map_100'))} | "
                f"{f(m.get('recall_100'))} | {f(m.get('mrr_10'))} | "
                f"{f(m.get('coverage'))} | {f(m.get('novelty'))} | "
                f"{f(m.get('novel_item_share'))} |"
            )
    lines += ["", "## Парные изменения (right − left; bootstrap 10000, seed 42)", ""]
    for key in sorted(payload["comparisons"]):
        for date, comp in sorted(payload["comparisons"][key].items()):
            for metric in ("recall_10", "recall_100", "mrr_10", "ndcg_10",
                           "ndcg_100", "precision_10", "map_100"):
                c = comp.get(metric)
                if not c or c.get("delta") is None:
                    continue
                lines.append(
                    f"- {key} · {date} · {metric}: Δ={c['delta']:+.6f} "
                    f"[{c['low']:+.6f}, {c['high']:+.6f}], W/T/L "
                    f"{c['wins']}/{c['ties']}/{c['losses']} (n={c['n_pairs']})"
                )
    lines += ["", "## SHAP (CatBoost ranker)", ""]
    for date, info in sorted(payload["shap"].items()):
        if info.get("status") != "ok":
            lines.append(f"- {date}: {info.get('status')}")
            continue
        top = ", ".join(
            f"{x['feature']}={x['mean_abs_shap']:.4f}"
            for x in info["top_features"][:5]
        )
        lines.append(
            f"- {date}: sample={info['sample_requests']} requests/{info['rows']} rows; "
            f"top mean|SHAP|: {top}"
        )
    lines += ["", "## Анализ ошибок", ""]
    for date, sources in sorted(payload["error_analysis"]["by_date"].items()):
        for source, info in sorted(sources.items()):
            if info.get("missing"):
                lines.append(f"- {date} · {source}: missing")
                continue
            lines.append(
                f"- {date} · {source}: scored={info['n_scored']}, "
                f"no_hit100={info['no_hit100']}, unreachable_targets={info['unreachable_targets']}; "
                f"history 1–2 Recall@100={f(info['history_1_2'].get('recall_100'))}, "
                f"3+ Recall@100={f(info['history_3plus'].get('recall_100'))}; "
                f"repeat hit100={info.get('repeat_targets', {}).get('n_hit100')}, "
                f"novel hit100={info.get('novel_targets', {}).get('n_hit100')}; "
                f"examples={info['no_hit_examples']}"
            )
    lines += ["", "## Проверка инференса", "",
              f"Статус: `{payload['inference_check']['status']}`; "
              "загрузка ALS/ranker и predict без fit и judgments."]
    for chk in payload["inference_check"]["checks"]:
        lines.append(
            f"- {chk['date']}: sample={chk['sample_requests']} requests, "
            f"keys_equal={chk['keys_equal']}, ranks_equal={chk['ranks_equal']}, "
            f"max_score_diff={chk['max_score_diff']}"
        )
    lines += ["", "## Ограничения", "",
              "- Расширенные метрики считаются на запросах с известными целями; "
              "NDCG использует гейны 2^label−1 (label 1/2/3), MAP@100 и Precision@10.",
              "- Novelty — средняя surprisal по просмотрам H; novel_item_share — доля "
              "выданных товаров вне истории пользователя. Coverage — уникальные товары / каталог.",
              "- SHAP и инференс выполняются на сохранённых train-артефактах без переобучения.",
              f"- Время анализа: {payload['timings']['total_sec']:.2f} с.",
              ""]
    return "\n".join(lines)


def _write_outputs(staging: Path, payload: dict, shap_rows: list[dict]) -> None:
    for name in ("extended_metrics.json", "comparisons.json", "error_analysis.json",
                 "shap.json", "inference_check.json"):
        key = {
            "extended_metrics.json": "metrics",
            "comparisons.json": "comparisons",
            "error_analysis.json": "error_analysis",
            "shap.json": "shap",
            "inference_check.json": "inference_check",
        }[name]
        (staging / name).write_text(
            json.dumps(payload[key], indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
    frames = payload.get("_per_frames", [])
    if frames:
        per = pl.concat(frames, how="vertical")
        per = per.sort(["date", "source", "request_id"])
    else:
        per = pl.DataFrame()
    per.write_parquet(staging / "per_request_extended.parquet")
    if shap_rows:
        pl.DataFrame(shap_rows).write_parquet(staging / "shap_values_sample.parquet")
    (staging / "report.md").write_text(_render_report(payload), encoding="utf-8")
    out_checks = {
        name: sha256_file(staging / name)
        for name in ("extended_metrics.json", "comparisons.json", "error_analysis.json",
                     "shap.json", "inference_check.json", "per_request_extended.parquet",
                     "report.md")
    }
    manifest = {
        "tool": "ranking-pipeline personal_analysis",
        "code_version": payload["code_version"],
        "versions": payload["versions"],
        "run_id": payload["run_id"],
        "personal_run": payload["personal_run"],
        "dates": payload["dates"],
        "sources": payload["sources"],
        "config_snapshot": payload["config_snapshot"],
        "test_used": False,
        "validation_used": False,
        "shap_status": {d: i.get("status") for d, i in payload["shap"].items()},
        "inference_status": payload["inference_check"]["status"],
        "timings": payload["timings"],
        "output_checksums": out_checks,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def run_personal_analysis(cfg, *, stage: str = "analyze", output_dir: str | Path | None = None) -> dict:
    if stage != "analyze":
        raise ValueError("personal_analysis supports only --stage analyze")
    from main import _validate_personal_analysis

    _validate_personal_analysis(cfg)
    normalized = validate_personal_analysis_config(OmegaConf.to_container(cfg, resolve=True))
    target_root = (
        Path(output_dir) if output_dir is not None
        else Path(normalized["output_root"]) / normalized["run_id"]
    )
    if target_root.exists() or target_root.is_symlink():
        raise FileExistsError(f"analysis output already exists: {target_root}")
    t_start = time.perf_counter()
    run_dir = Path(normalized["personal_run"])
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    budget = int(meta.get("personal_config", {}).get("personal", {}).get("list_size", 100))
    cache = InputCache()
    run = load_personal_run(
        run_dir, cache=cache, expected_debug=bool(cfg.general.debug),
        expected_budget=budget,
    )
    metrics_by_date: dict[str, dict] = {}
    per_frames = []
    error_by_date: dict[str, dict] = {}
    extended_per: dict[tuple[str, str], pl.DataFrame] = {}
    ks = tuple(normalized["metrics"]["ks"])
    precision_k = normalized["metrics"]["precision_k"]
    map_k = normalized["metrics"]["map_k"]
    for date in normalized["dates"]:
        tag = run.tag_for(date, "train")
        summary = run.summaries[tag]
        slice_dir = Path(str(run.slices[tag]["slice_dir"]).replace("\\", "/"))
        history = pl.read_parquet(slice_dir / "history_events.parquet")
        requests = pl.read_parquet(
            slice_dir / "requests.parquet", columns=[REQUEST_ID, "user_id"]
        )
        catalog_size = int(summary.get("catalog") or 0)
        all_judgments = run.judgments(date)
        user_items = (
            history.select(["user_id", ITEM_ID]).unique().group_by("user_id").len()
            if history.height else pl.DataFrame(schema={"user_id": pl.String, "len": pl.Int64})
        )
        user_item_map = {
            str(u): int(n) for u, n in user_items.select(["user_id", "len"]).iter_rows()
        }
        user_by_request = {
            str(r): str(u) for r, u in requests.select([REQUEST_ID, "user_id"]).iter_rows()
        }
        metrics_by_date[date] = {}
        error_by_date[date] = {}
        for source in normalized["sources"]:
            if source not in summary.get("sources", {}):
                metrics_by_date[date][source] = {"status": "missing"}
                error_by_date[date][source] = {"missing": True}
                continue
            protocol = summary["sources"][source].get("protocol", "main")
            goals = all_judgments
            if protocol == "novel":
                goals = goals.filter(pl.col("is_novel"))
            goals = goals.filter(pl.col(LABEL) > 0)
            scored_ids = sorted(goals[REQUEST_ID].unique().to_list())
            candidates = _load_candidates(run, date, source, scored_ids)
            ext, per = extended_metrics(
                scored_ids, candidates, goals,
                history=history, requests=requests,
                catalog_size=catalog_size, ks=ks,
                precision_k=precision_k, map_k=map_k,
            )
            combined = {**_summary_metrics(run, date, source), **ext}
            metrics_by_date[date][source] = combined
            per = per.with_columns(
                pl.lit(date).alias("date"),
                pl.lit(source).alias("source"),
            )
            extended_per[(date, source)] = per
            per_frames.append(per)
            # Существующие recall/mrr per request для парных сравнений.
            wide_existing = _personal_wide(run.per_requests[tag], source)
            merged_per = per.join(
                wide_existing.select([REQUEST_ID, "recall_10", "recall_100", "mrr_10",
                                      "status_recall_10", "status_recall_100", "status_mrr_10"]),
                on=REQUEST_ID, how="left",
            )
            # Error analysis по сохранённым пер-реквест значениям и extended.
            existing = run.per_requests[tag].filter(pl.col("source") == source)
            rec100 = existing.filter((pl.col("metric") == "recall") & (pl.col("k") == 100))
            scored_set = set(scored_ids)
            rec_scored = rec100.filter(pl.col(REQUEST_ID).is_in(scored_ids))
            no_hit_ids = sorted(
                rec_scored.filter((pl.col("status") == "scored") & (pl.col("value") == 0))[
                    REQUEST_ID
                ].to_list()
            )
            hist_stats = {}
            for name, pred in (
                ("history_1_2", lambda n: n <= 2),
                ("history_3plus", lambda n: n > 2),
            ):
                sub_ids = [
                    rid for rid in scored_ids
                    if pred(user_item_map.get(user_by_request.get(rid, ""), 0))
                ]
                if not sub_ids:
                    hist_stats[name] = {}
                    continue
                sub_per = per.filter(pl.col(REQUEST_ID).is_in(sub_ids))
                sub_metrics = {
                    "n_scored": len(sub_ids),
                    "recall_100": float(
                        merged_per.filter(pl.col(REQUEST_ID).is_in(sub_ids))["recall_100"].mean()
                    ),
                    "mrr_10": float(
                        merged_per.filter(pl.col(REQUEST_ID).is_in(sub_ids))["mrr_10"].mean()
                    ),
                    "ndcg_100": float(sub_per["ndcg_100"].mean()) if sub_per.height else None,
                    "precision_10": float(sub_per["precision_10"].mean()) if sub_per.height else None,
                    "map_100": float(sub_per["map_100"].mean()) if sub_per.height else None,
                }
                hist_stats[name] = sub_metrics
            error_by_date[date][source] = {
                "missing": False,
                "n_scored": len(scored_ids),
                "no_hit100": len(no_hit_ids),
                "no_hit_examples": no_hit_ids[:5],
                "unreachable_targets": int(summary["sources"][source].get("n_unreachable", 0)),
                "history_1_2": hist_stats.get("history_1_2", {}),
                "history_3plus": hist_stats.get("history_3plus", {}),
                "novel_targets": summary.get("subgroups", {}).get(source, {}).get("novel_targets", {}),
                "repeat_targets": summary.get("subgroups", {}).get(source, {}).get("repeat_targets", {}),
                "short_history_requests": sum(
                    1 for rid in scored_ids
                    if user_item_map.get(user_by_request.get(rid, ""), 0) <= 2
                ),
                "long_history_requests": sum(
                    1 for rid in scored_ids
                    if user_item_map.get(user_by_request.get(rid, ""), 0) > 2
                ),
            }
    # Парные сравнения extended + существующих recall/mrr.
    paired_source_keys = {}
    for date in normalized["dates"]:
        tag = run.tag_for(date, "train")
        for left, right in (
            ("recent_then_pop", "hybrid"),
            ("hybrid", "hybrid_ranked"),
            ("novel_only_pop", "novel_als"),
        ):
            if (date, left) not in extended_per or (date, right) not in extended_per:
                continue
            lw = _personal_wide(run.per_requests[tag], left).join(
                extended_per[(date, left)], on=REQUEST_ID, how="inner"
            )
            rw = _personal_wide(run.per_requests[tag], right).join(
                extended_per[(date, right)], on=REQUEST_ID, how="inner"
            )
            metric_cols = ["recall_10", "recall_100", "mrr_10"]
            right_cols = [REQUEST_ID]
            for m in metric_cols:
                right_cols += [m, f"status_{m}"]
            ljoin = lw.join(
                rw.select(right_cols), on=REQUEST_ID, how="inner", suffix="_r"
            )
            comp = {}
            for m in metric_cols:
                sel = ljoin.filter(
                    (pl.col(f"status_{m}") == "scored")
                    & (pl.col(f"status_{m}_r") == "scored")
                )
                comp[m] = paired_bootstrap_metric(
                    sel[m].to_numpy(), sel[f"{m}_r"].to_numpy(), n_boot=10000, seed=42
                )
            ext_pair = _paired_extended(
                extended_per[(date, left)], extended_per[(date, right)],
                ["ndcg_10", "ndcg_100", "precision_10", "map_100"],
            )
            comp.update(ext_pair)
            paired_source_keys.setdefault(f"{left}_to_{right}", {})[date] = comp
    shap_metrics, shap_rows_meta = _shap_for_run(run, normalized["dates"], normalized)
    inference = _inference_check(run, normalized["dates"], normalized)
    payload = {
        "tool": "ranking-pipeline personal_analysis",
        "run_id": normalized["run_id"],
        "code_version": _code_version(),
        "versions": _versions(),
        "test_used": False,
        "validation_used": False,
        "personal_run": normalized["personal_run"],
        "dates": normalized["dates"],
        "sources": normalized["sources"],
        "config_snapshot": OmegaConf.to_container(cfg, resolve=True),
        "metrics": metrics_by_date,
        "comparisons": paired_source_keys,
        "shap": shap_metrics,
        "error_analysis": {"by_date": error_by_date},
        "inference_check": inference,
        "timings": {
            "total_sec": float(time.perf_counter() - t_start),
            "read_check_sec": float(cache.timings["read_check_sec"]),
        },
        "_per_frames": per_frames,
    }
    target_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".analysis-staging-", dir=target_root.parent))
    try:
        _write_outputs(staging, payload, shap_rows_meta["rows"])
        if target_root.exists() or target_root.is_symlink():
            raise FileExistsError(f"analysis output already exists: {target_root}")
        staging.rename(target_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "output_dir": target_root,
        "metadata": {k: v for k, v in payload.items() if k != "_per_frames"},
        "stage": stage,
        "summary": {
            "shap_status": {d: i.get("status") for d, i in shap_metrics.items()},
            "inference_status": inference["status"],
        },
    }


__all__ = [
    "validate_personal_analysis_config",
    "run_personal_analysis",
]
