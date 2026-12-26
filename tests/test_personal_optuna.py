"""Тесты 13b: Optuna ALS на временных train-фолдах и переиспользование стадий."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from src.personal.optuna import run_personal_optuna, validate_personal_optuna_config
from tests.test_personal_ranking import _two_train_slices


def _optuna_cfg(tmp_path: Path, slices: list[dict], **experiment_overrides):
    experiment = {
        "n_trials": 1,
        "timeout_sec": 120,
        "sampler_seed": 42,
        "objective_metric": "hybrid_recall_100",
        "objective_dates": ["2015-08-10"],
        "search_space": {
            "factors": [2, 4],
            "regularization": {"low": 0.1, "high": 0.2, "log": False},
            "iterations": [1],
        },
    }
    experiment.update(experiment_overrides)
    return OmegaConf.create({
        "general": {"seed": 42, "debug": False},
        "personal_optuna": {
            "output_root": str(tmp_path / "optuna"),
            "trial_output_root": str(tmp_path / "optuna_trials"),
            "run_id": "p_opt_test",
            "history_days": 28,
            "list_size": 100,
            "chunk_size": 2,
            "sources": ["recent_then_pop", "hybrid", "novel_als"],
            "metrics": {"ks": [10, 100], "min_label": 1},
            "slices": [
                {"slice_dir": s["slice_dir"], "split": "train",
                 "cutoff_utc": s["cutoff_utc"]}
                for s in slices
            ],
            "baseline": {
                "factors": 2, "regularization": 0.2, "alpha": 1.0,
                "iterations": 1, "random_state": 42, "num_threads": 2,
                "use_cg": True,
            },
            "experiment": experiment,
        },
    })


def test_personal_optuna_runs_limited_experiment_and_publishes(tmp_path):
    slices = _two_train_slices(tmp_path)
    cfg = _optuna_cfg(tmp_path, slices)
    normalized = validate_personal_optuna_config(cfg)
    assert normalized["objective_metric"] == "hybrid_recall_100"
    info = run_personal_optuna(cfg, stage="optuna")
    out = info["output_dir"]
    for name in ("experiment.json", "trials.csv", "report.md", "manifest.json"):
        assert (out / name).is_file()
    payload = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
    assert payload["test_used"] is False
    assert payload["validation_used"] is False
    assert payload["objective_dates"] == ["2015-08-10"]
    assert payload["best"]["number"] is not None
    assert len(payload["trials"]) == 1
    assert payload["trials"][0]["state"] == "COMPLETE"
    assert payload["baseline"]["objective"] == pytest.approx(
        payload["baseline"]["dates"]["2015-08-10"]["sources"]["hybrid"]["recall_100"]
    )
    assert payload["timings"]["total_sec"] > 0
    # Следующий запуск с тем же run_id не перезаписывает каталоги.
    with pytest.raises(FileExistsError):
        run_personal_optuna(cfg, stage="optuna")


def test_personal_optuna_validation_rejects_bad_space_and_validation_date(tmp_path):
    slices = _two_train_slices(tmp_path)
    cfg = _optuna_cfg(tmp_path, slices)
    bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad.personal_optuna.experiment.objective_dates = ["2015-08-24"]
    with pytest.raises(ValueError, match="objective_dates"):
        validate_personal_optuna_config(bad)
    bad2 = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad2.personal_optuna.experiment.search_space = {"alpha": [1.0]}
    with pytest.raises(ValueError, match="search_space"):
        validate_personal_optuna_config(bad2)
    bad3 = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    bad3.personal_optuna.experiment.n_trials = 0
    with pytest.raises(ValueError, match="n_trials"):
        validate_personal_optuna_config(bad3)
