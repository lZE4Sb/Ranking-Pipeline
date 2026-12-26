"""Узкий Optuna-эксперимент 13b: подбор параметров ALS на train-фолдах."""

from __future__ import annotations

import csv
import json
import math
import platform
import re
import shutil
import subprocess
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from src.compare.pipeline import _compare_wide_personal, _personal_wide
from src.compare.reader import InputCache, load_personal_run
from src.personal.pipeline import _policy_snapshot, run_personal

PERSONAL_TRAIN_DATES = ("2015-08-03", "2015-08-10", "2015-08-17")
SEARCH_KEYS = {"factors", "regularization", "iterations"}
SOURCE_KEYS = ("recent_then_pop", "hybrid", "novel_als", "novel_only_pop")
SUMMARY_SOURCES = SOURCE_KEYS


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


def _is_number(value) -> bool:
    return type(value) in (int, float)


def _code_version() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "polars", "implicit", "scipy", "threadpoolctl", "optuna"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _personal_config(cfg, slices: list[dict], als_params: dict, run_id: str) -> object:
    po = cfg.personal_optuna
    return OmegaConf.create({
        "general": {"seed": int(cfg.general.seed), "debug": bool(cfg.general.debug)},
        "personal": {
            "output_root": str(Path(str(po.trial_output_root)) / str(po.run_id)),
            "run_id": run_id,
            "history_days": int(po.history_days),
            "list_size": int(po.list_size),
            "chunk_size": int(po.chunk_size),
            "sources": [str(s) for s in po.sources],
            "slices": [
                {
                    "slice_dir": str(s["slice_dir"]),
                    "split": str(s["split"]),
                    "cutoff_utc": str(s["cutoff_utc"]),
                }
                for s in slices
            ],
            "als": {
                "factors": int(als_params["factors"]),
                "regularization": float(als_params["regularization"]),
                "alpha": float(als_params["alpha"]),
                "iterations": int(als_params["iterations"]),
                "random_state": int(als_params["random_state"]),
                "num_threads": int(als_params["num_threads"]),
                "use_cg": bool(als_params["use_cg"]),
            },
            "metrics": {
                "ks": [int(k) for k in po.metrics.ks],
                "min_label": int(po.metrics.min_label),
            },
        },
    })


def _source_snapshot(metrics: dict) -> dict:
    keys = (
        "n_requests", "n_scored", "n_no_target", "n_targets",
        "n_unreachable", "n_hit10", "n_hit100", "recall_10",
        "recall_100", "mrr_10", "target_share", "n_underfilled",
        "n_empty_outputs", "catalog_coverage", "backfill_share",
        "groups_nonconstant", "positive_pairs", "protocol",
    )
    return {k: metrics.get(k) for k in keys if k in metrics}


def _collect_run(run_info: dict, objective_dates: list[str], objective_metric: str) -> dict:
    root = Path(run_info["output_dir"])
    target = {
        "output_dir": str(root),
        "dates": {},
    }
    objective_values = []
    for tag in run_info["metadata"]["slices"]:
        cutoff = run_info["metadata"]["slices"][tag]["cutoff_utc"][:10]
        summary = json.loads((root / tag / "summary.json").read_text(encoding="utf-8"))
        sources = summary.get("sources", {})
        per_source = {
            src: _source_snapshot(sources[src])
            for src in SUMMARY_SOURCES if src in sources
        }
        target["dates"][cutoff] = {
            "tag": tag,
            "sources": per_source,
        }
        if cutoff in objective_dates:
            value = (sources.get("hybrid") or {}).get("recall_100")
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f"trial has no {objective_metric} for {cutoff}")
            objective_values.append(float(value))
    if objective_metric != "hybrid_recall_100":
        raise ValueError("only hybrid_recall_100 objective is supported")
    if not objective_values:
        raise ValueError("objective dates produced no values")
    target["objective"] = float(sum(objective_values) / len(objective_values))
    target["timings"] = dict(run_info["metadata"].get("timings", {}))
    target["peak_memory_bytes"] = run_info["metadata"].get("peak_memory_bytes")
    target["code_version"] = run_info["metadata"].get("code_version")
    return target


def _run_candidate(
    cfg,
    *,
    slices: list[dict],
    params: dict,
    run_id: str,
    objective_dates: list[str],
    objective_metric: str,
) -> dict:
    pcfg = _personal_config(cfg, slices, params, run_id)
    t0 = time.perf_counter()
    info = run_personal(pcfg, stage="all")
    elapsed = time.perf_counter() - t0
    collected = _collect_run(info, objective_dates, objective_metric)
    collected["run_id"] = run_id
    collected["params"] = {k: params[k] for k in (
        "factors", "regularization", "alpha", "iterations",
        "random_state", "num_threads", "use_cg",
    )}
    collected["duration_sec"] = float(elapsed)
    collected["personal_config_sha256"] = None
    return collected


def validate_personal_optuna_config(root) -> dict:
    if isinstance(root, dict):
        data = root
    else:
        data = OmegaConf.to_container(root, resolve=True)
    _require("personal_optuna" in data, "missing personal_optuna section")
    for other in ("retailrocket", "personal", "compare", "data", "retrieval",
                  "metrics", "model", "search", "feature_experiment",
                  "benchmark", "hybrid", "rerank", "policies"):
        _require(other not in data, f"personal_optuna profile cannot contain '{other}'")
    general = data.get("general")
    _require(isinstance(general, dict), "general section required")
    _require(type(general.get("seed")) is int and 0 <= general["seed"] < 2**32,
             "general.seed invalid")
    _require(type(general.get("debug")) is bool, "general.debug must be bool")
    po = data.get("personal_optuna")
    _require(hasattr(po, "get"), "personal_optuna must be a mapping")
    for name in ("output_root", "trial_output_root"):
        value = po.get(name)
        _require(isinstance(value, str) and value.strip(), f"personal_optuna.{name} invalid")
    run_id = po.get("run_id")
    _require(isinstance(run_id, str) and bool(run_id) and run_id not in (".", "..")
             and re.fullmatch(r"[A-Za-z0-9._-]+", run_id),
             "personal_optuna.run_id invalid")
    for name in ("history_days", "list_size", "chunk_size"):
        value = po.get(name)
        _require(type(value) is int and value > 0, f"personal_optuna.{name} invalid")
    _require(int(po["list_size"]) <= 100, "personal_optuna.list_size must be <= 100")
    slices = po.get("slices")
    _require(isinstance(slices, list) and bool(slices), "personal_optuna.slices required")
    parsed_slices = []
    seen_dates = set()
    from src.retailrocket.io import parse_cutoff

    for raw in slices:
        _require(hasattr(raw, "get"), "slice must be mapping")
        slice_dir = raw.get("slice_dir")
        _require(isinstance(slice_dir, str) and slice_dir.strip(), "slice_dir invalid")
        split = raw.get("split")
        _require(split == "train", "personal_optuna allows train slices only")
        cutoff = str(raw.get("cutoff_utc"))
        parsed = parse_cutoff(cutoff)
        day = parsed.strftime("%Y-%m-%d")
        _require(day in PERSONAL_TRAIN_DATES, f"unsupported train date {day}")
        _require(day not in seen_dates, f"duplicate slice date {day}")
        seen_dates.add(day)
        parsed_slices.append({"slice_dir": slice_dir, "split": "train", "cutoff_utc": cutoff})
    baseline = po.get("baseline")
    _require(isinstance(baseline, dict), "personal_optuna.baseline required")
    for name in ("factors", "iterations", "random_state", "num_threads"):
        _require(type(baseline.get(name)) is int and baseline[name] > 0,
                 f"baseline.{name} invalid")
    for name in ("regularization", "alpha"):
        value = baseline.get(name)
        _require(_is_number(value) and math.isfinite(float(value)) and float(value) >= 0,
                 f"baseline.{name} invalid")
    _require(type(baseline.get("use_cg")) is bool, "baseline.use_cg must be bool")
    # Проверяем остальные поля ALS/срезов через общий personal-валидатор.
    from main import _validate_personal

    probe_personal = _personal_config(
        OmegaConf.create(data), parsed_slices, baseline, "validation_probe"
    )
    _validate_personal(probe_personal)
    sources = [str(s) for s in po.get("sources", [])]
    _require(bool(sources) and set(sources).issubset(set(SOURCE_KEYS) | {"pop", "als"}),
             "personal_optuna.sources invalid")
    _require("recent_then_pop" in sources and "hybrid" in sources,
             "personal_optuna.sources must include recent_then_pop and hybrid")
    experiment = po.get("experiment")
    _require(isinstance(experiment, dict), "personal_optuna.experiment required")
    n_trials = experiment.get("n_trials")
    _require(type(n_trials) is int and n_trials > 0, "experiment.n_trials invalid")
    timeout_sec = experiment.get("timeout_sec")
    _require(timeout_sec is None or (_is_number(timeout_sec) and math.isfinite(float(timeout_sec)) and float(timeout_sec) > 0),
             "experiment.timeout_sec invalid")
    seed = experiment.get("sampler_seed", int(data["general"]["seed"]))
    _require(type(seed) is int, "experiment.sampler_seed invalid")
    metric = experiment.get("objective_metric", "hybrid_recall_100")
    _require(metric == "hybrid_recall_100", "only hybrid_recall_100 objective is supported")
    objective_dates = experiment.get("objective_dates")
    _require(isinstance(objective_dates, list) and bool(objective_dates)
             and all(isinstance(d, str) and d for d in objective_dates)
             and len(set(objective_dates)) == len(objective_dates),
             "experiment.objective_dates invalid")
    _require(set(objective_dates).issubset(seen_dates),
             "objective_dates must be a subset of slice dates")
    space = experiment.get("search_space")
    _require(isinstance(space, dict) and bool(space), "experiment.search_space required")
    _require(set(space).issubset(SEARCH_KEYS), "search_space has unsupported keys")
    if "factors" in space:
        vals = space["factors"]
        _require(isinstance(vals, list) and bool(vals)
                 and all(type(v) is int and v > 0 for v in vals)
                 and len(set(vals)) == len(vals), "search_space.factors invalid")
    if "iterations" in space:
        vals = space["iterations"]
        _require(isinstance(vals, list) and bool(vals)
                 and all(type(v) is int and v > 0 for v in vals)
                 and len(set(vals)) == len(vals), "search_space.iterations invalid")
    if "regularization" in space:
        reg = space["regularization"]
        _require(hasattr(reg, "get"), "search_space.regularization must be mapping")
        low, high = reg.get("low"), reg.get("high")
        _require(_is_number(low) and _is_number(high) and 0 < float(low) <= float(high),
                 "search_space.regularization range invalid")
        _require(type(reg.get("log", False)) is bool, "regularization.log must be bool")
    return {
        "general": {"seed": int(general["seed"]), "debug": bool(general["debug"])},
        "output_root": str(po["output_root"]),
        "trial_output_root": str(po["trial_output_root"]),
        "run_id": str(run_id),
        "baseline": dict(baseline),
        "slices": parsed_slices,
        "objective_dates": list(objective_dates),
        "objective_metric": metric,
        "experiment": dict(experiment),
    }


def _render_report(payload: dict) -> str:
    base = payload["baseline"]
    best = payload["best"]
    lines = [
        "# 13b: узкий Optuna-эксперимент по параметрам ALS",
        "",
        f"Цель: `{payload['objective_metric']}` (среднее по train-датам "
        f"{', '.join(payload['objective_dates'])}). "
        "Validation и test не использовались; запуск ограничен бюджетом "
        f"{payload['budget']['n_trials']} trials, timeout={payload['budget']['timeout_sec']} с.",
        "",
        "## Условия",
        "",
        f"- debug-срезы (seed={payload['general']['seed']}, полная история и индекс): "
        + ", ".join(
            f"{s['cutoff_utc'][:10]} (`{s['slice_dir']}`)" for s in payload["slices"]
        ),
        "- источники: " + ", ".join(payload["sources"]),
        "- baseline ALS: " + json.dumps(base["params"], ensure_ascii=False, sort_keys=True),
        "",
        "## Результаты trials",
        "",
        "| Trial | factors | regularization | iterations | objective | hybrid R@10 | hybrid R@100 | novel_als R@100 | время, с |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tr in payload["trials"]:
        if tr["state"] != "COMPLETE":
            lines.append(f"| {tr['number']} | — | — | — | — | — | — | — | {tr.get('duration_sec', 0):.2f} |")
            continue
        p = tr["params"]
        d = tr["dates"].get(payload["objective_dates"][0], {})
        h = (d.get("sources") or {}).get("hybrid", {})
        na = (d.get("sources") or {}).get("novel_als", {})
        lines.append(
            f"| {tr['number']} | {p['factors']} | {p['regularization']:.4g} | "
            f"{p['iterations']} | {tr['objective']:.6f} | "
            f"{h.get('recall_10', float('nan')):.6f} | {h.get('recall_100', float('nan')):.6f} | "
            f"{na.get('recall_100', float('nan')):.6f} | {tr.get('duration_sec', 0):.2f} |"
        )
    bp = best["params"]
    lines += [
        "",
        "## Выбранные параметры",
        "",
        f"Лучший trial: **{best['number']}** — "
        f"factors={bp['factors']}, regularization={bp['regularization']:.6g}, "
        f"iterations={bp['iterations']}, objective={best['objective']:.6f} "
        f"(baseline {base['objective']:.6f}, Δ={best['objective'] - base['objective']:+.6f}).",
        "",
        "| Дата | Цепочка | Recall@10 | Recall@100 | MRR@10 | n_scored |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for date in sorted(best["dates"]):
        for label, item in (("baseline", base), ("best", best)):
            for src in ("hybrid", "novel_als", "recent_then_pop"):
                m = (item["dates"].get(date, {}).get("sources") or {}).get(src)
                if not m:
                    continue
                lines.append(
                    f"| {date} | {label}:{src} | {m.get('recall_10'):.6f} | "
                    f"{m.get('recall_100'):.6f} | {m.get('mrr_10'):.6f} | {m.get('n_scored')} |"
                )
    lines += ["", "## Парные изменения best − baseline (bootstrap 10000, seed 42)", ""]
    for date, comps in sorted(payload.get("paired_best_vs_baseline", {}).items()):
        for src, metrics in sorted(comps.items()):
            for metric in ("recall_10", "recall_100", "mrr_10"):
                c = metrics.get(metric)
                if not c:
                    continue
                lines.append(
                    f"- {date} · {src} · {metric}: Δ={c['delta']:+.6f} "
                    f"[{c['low']:+.6f}, {c['high']:+.6f}], W/T/L "
                    f"{c['wins']}/{c['ties']}/{c['losses']} (n={c['n_pairs']})"
                )
    lines += [
        "",
        "## Ограничения",
        "",
        "- Эксперимент выполнен на debug-срезах (10% запросов, полная история и ALS-индекс); "
        "это узкий ограниченный пилот для выбора ALS-параметров, не итоговая оценка профиля.",
        "- Validation 24.08 и test не использовались; профиль по умолчанию не переключался.",
        "- Стоимость trial включает общий retrieve/evaluate; отдельного замера по источникам нет.",
        f"- Время чтения/проверки и расчёта сохранено в experiment.json/manifest; "
        f"всего {payload['timings']['total_sec']:.2f} с.",
        "",
    ]
    return "\n".join(lines)


def _write_outputs(staging: Path, payload: dict) -> None:
    (staging / "experiment.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    columns = [
        "number", "state", "score", "factors", "regularization", "iterations",
        "hybrid_recall_10", "hybrid_recall_100", "novel_als_recall_100",
        "hybrid_mrr_10", "duration_sec", "run_dir",
    ]
    with (staging / "trials.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for tr in payload["trials"]:
            first_date = payload["objective_dates"][0]
            d = tr.get("dates", {}).get(first_date, {})
            h = (d.get("sources") or {}).get("hybrid", {})
            na = (d.get("sources") or {}).get("novel_als", {})
            writer.writerow({
                "number": tr["number"], "state": tr["state"],
                "score": tr.get("objective"),
                "factors": tr.get("params", {}).get("factors"),
                "regularization": tr.get("params", {}).get("regularization"),
                "iterations": tr.get("params", {}).get("iterations"),
                "hybrid_recall_10": h.get("recall_10"),
                "hybrid_recall_100": h.get("recall_100"),
                "novel_als_recall_100": na.get("recall_100"),
                "hybrid_mrr_10": h.get("mrr_10"),
                "duration_sec": tr.get("duration_sec"),
                "run_dir": tr.get("output_dir"),
            })
    (staging / "report.md").write_text(_render_report(payload), encoding="utf-8")
    from src.compare.reader import sha256_file

    payload = dict(payload)
    payload["output_checksums"] = {
        name: sha256_file(staging / name)
        for name in ("experiment.json", "trials.csv", "report.md")
    }
    (staging / "manifest.json").write_text(
        json.dumps({
            "run_id": payload["run_id"],
            "code_version": payload["code_version"],
            "versions": payload["versions"],
            "config_snapshot": payload["config_snapshot"],
            "slices": payload["slices"],
            "objective": payload["objective_metric"],
            "objective_dates": payload["objective_dates"],
            "budget": payload["budget"],
            "best_trial": payload["best"]["number"],
            "best_params": payload["best"]["params"],
            "best_objective": payload["best"]["objective"],
            "baseline_objective": payload["baseline"]["objective"],
            "test_used": False,
            "validation_used": False,
            "timings": payload["timings"],
            "output_checksums": payload["output_checksums"],
        }, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def _paired_best_vs_baseline(
    best_dir: Path, baseline_dir: Path, *, debug: bool, budget: int,
    dates: list[str],
) -> dict:
    cache = InputCache()
    best_run = load_personal_run(best_dir, cache=cache, expected_debug=debug, expected_budget=budget)
    base_run = load_personal_run(baseline_dir, cache=cache, expected_debug=debug, expected_budget=budget)
    out = {}
    for date in sorted(dates):
        out[date] = {}
        for src in ("hybrid", "novel_als"):
            btag = best_run.tag_for(date, "train")
            otag = base_run.tag_for(date, "train")
            if src not in best_run.summaries[btag].get("sources", {}) or src not in base_run.summaries[otag].get("sources", {}):
                continue
            if int(best_run.summaries[btag]["sources"][src].get("n_scored") or 0) == 0:
                continue
            if int(base_run.summaries[otag]["sources"][src].get("n_scored") or 0) == 0:
                continue
            bw = _personal_wide(best_run.per_requests[btag], src)
            ow = _personal_wide(base_run.per_requests[otag], src)
            out[date][src] = _compare_wide_personal(
                ow, bw, n_boot=10000, seed=42,
            )
    return out


def run_personal_optuna(cfg, *, stage: str = "optuna", output_dir: str | Path | None = None) -> dict:
    if stage != "optuna":
        raise ValueError("personal_optuna supports only --stage optuna")
    from main import _validate_personal_optuna

    _validate_personal_optuna(cfg)
    import optuna

    normalized = validate_personal_optuna_config(OmegaConf.to_container(cfg, resolve=True))
    debug = normalized["general"]["debug"]
    po = cfg.personal_optuna
    objective_dates = normalized["objective_dates"]
    objective_metric = normalized["objective_metric"]
    experiment_cfg = normalized["experiment"]
    slices = normalized["slices"]
    baseline_params = normalized["baseline"]
    target_root = (
        Path(output_dir)
        if output_dir is not None
        else Path(normalized["output_root"]) / normalized["run_id"]
    )
    if target_root.exists() or target_root.is_symlink():
        raise FileExistsError(f"optuna output already exists: {target_root}")
    trial_root = Path(normalized["trial_output_root"]) / normalized["run_id"]
    if trial_root.exists():
        raise FileExistsError(
            f"optuna trial output already exists: {trial_root}; use a new run_id"
        )
    trial_root.mkdir(parents=True, exist_ok=False)
    t_start = time.perf_counter()
    results_by_number: dict[int, dict] = {}
    failure = None
    try:
        baseline = _run_candidate(
            cfg, slices=slices, params=baseline_params, run_id="baseline",
            objective_dates=objective_dates, objective_metric=objective_metric,
        )
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=int(experiment_cfg.get("sampler_seed", normalized["general"]["seed"]))),
        )
        space = dict(experiment_cfg.get("search_space", {}))

        def objective(trial):
            params = dict(baseline_params)
            if "factors" in space:
                params["factors"] = trial.suggest_categorical("factors", list(space["factors"]))
            if "regularization" in space:
                reg = space["regularization"]
                params["regularization"] = trial.suggest_float(
                    "regularization", float(reg["low"]), float(reg["high"]),
                    log=bool(reg.get("log", False)),
                )
            if "iterations" in space:
                params["iterations"] = trial.suggest_categorical("iterations", list(space["iterations"]))
            run_id = f"trial_{trial.number:03d}"
            result = _run_candidate(
                cfg, slices=slices, params=params, run_id=run_id,
                objective_dates=objective_dates, objective_metric=objective_metric,
            )
            results_by_number[trial.number] = result
            trial.set_user_attr("result", {
                "objective": result["objective"],
                "params": result["params"],
                "dates": result["dates"],
                "duration_sec": result["duration_sec"],
                "output_dir": result["output_dir"],
            })
            return float(result["objective"])

        study.optimize(
            objective,
            n_trials=int(experiment_cfg["n_trials"]),
            timeout=experiment_cfg.get("timeout_sec"),
        )
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            raise ValueError("optuna produced no completed trials")
        best_trial = study.best_trial
        best_result = results_by_number[best_trial.number]
        # Сводка trials в стабильном порядке.
        trials_payload = []
        for tr in sorted(study.trials, key=lambda t: t.number):
            entry = {
                "number": int(tr.number),
                "state": str(tr.state.name if hasattr(tr.state, "name") else tr.state),
                "params": dict(tr.params),
                "duration_sec": None,
            }
            res = results_by_number.get(tr.number)
            if res is not None:
                entry.update({
                    "objective": res["objective"],
                    "params": res["params"],
                    "dates": res["dates"],
                    "duration_sec": res["duration_sec"],
                    "output_dir": res["output_dir"],
                    "timings": res["timings"],
                    "peak_memory_bytes": res["peak_memory_bytes"],
                })
            trials_payload.append(entry)
        paired = _paired_best_vs_baseline(
            Path(best_result["output_dir"]), Path(baseline["output_dir"]),
            debug=debug, budget=int(po.list_size),
            dates=objective_dates,
        )
        payload = {
            "tool": "ranking-pipeline personal_optuna",
            "run_id": normalized["run_id"],
            "code_version": _code_version(),
            "versions": _versions(),
            "test_used": False,
            "validation_used": False,
            "debug": debug,
            "general": normalized["general"],
            "sources": [str(s) for s in po.sources],
            "slices": slices,
            "objective_metric": objective_metric,
            "objective_dates": objective_dates,
            "budget": {
                "n_trials": int(experiment_cfg["n_trials"]),
                "completed_trials": len(completed),
                "timeout_sec": experiment_cfg.get("timeout_sec"),
            },
            "search_space": space,
            "trial_output_root": str(trial_root),
            "config_snapshot": OmegaConf.to_container(cfg, resolve=True),
            "baseline": baseline,
            "trials": trials_payload,
            "best": {
                "number": int(best_trial.number),
                "params": best_result["params"],
                "objective": best_result["objective"],
                "dates": best_result["dates"],
                "output_dir": best_result["output_dir"],
            },
            "delta_objective_vs_baseline": float(
                best_result["objective"] - baseline["objective"]
            ),
            "paired_best_vs_baseline": paired,
            "timings": {
                "total_sec": float(time.perf_counter() - t_start),
                "baseline_sec": float(baseline["duration_sec"]),
                "trials_sec": float(sum(
                    t.get("duration_sec") or 0.0 for t in trials_payload
                )),
            },
            "limitations": [
                "debug slices with full history/index; bounded pilot, not final production evaluation",
                "validation and test were not used",
                "no profile default was switched",
            ],
        }
        target_root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".optuna-staging-", dir=target_root.parent))
        try:
            _write_outputs(staging, payload)
            if target_root.exists() or target_root.is_symlink():
                raise FileExistsError(f"optuna output already exists: {target_root}")
            staging.rename(target_root)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    except Exception as exc:
        failure = exc
        raise
    return {
        "output_dir": target_root,
        "metadata": payload,
        "stage": stage,
        "summary": {
            "best_objective": payload["best"]["objective"],
            "baseline_objective": payload["baseline"]["objective"],
            "best_params": payload["best"]["params"],
        },
    }


__all__ = [
    "validate_personal_optuna_config",
    "run_personal_optuna",
]
