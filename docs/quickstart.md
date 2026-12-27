# Быстрый старт

## 1. Окружение

Проект проверен на Windows x64, Python 3.11 (в CI/контейнере также Linux x64).
Основное окружение — conda `ranking_env`:

```powershell
conda env create -f environment.yml
conda activate ranking_env
python -m pip check
python -m pytest -q
```

Optional-группы из `pyproject.toml`:

| Группа | Назначение | Основные пакеты |
|---|---|---|
| `personal` | ALS/гибрид RetailRocket | `implicit==0.7.3`, `scipy`, `threadpoolctl` |
| `optuna` | подбор ALS (13b) | `optuna==5.1.0` |
| `analysis` | SHAP/анализ (14) | `shap==0.46.0` (держит NumPy < 2) |
| `api` | HTTP-инференс (15) | `fastapi`, `uvicorn`, `httpx` |

Важно: NumPy должен оставаться `1.26.4` (требование CatBoost 1.2.7); ставить
`shap` только версии `0.46.0`. Для Windows при прямом запуске Python дочерние
процессы MKL могут требовать `Library\bin` в `PATH` (в `main.py` и
`tests/conftest.py` это уже добавляется).

## 2. Данные

- **RetailRocket**: `data/retailrocket/raw/events.csv`, 94 237 913 байт,
  SHA-256 `3745aa83238b1e6d44d8fda209807899f420084398f94ddf745f3cbcfecbf9e7`
  (CC BY-NC-SA 4.0, некоммерческий эксперимент; файл не коммитится).
- **WANDS**: закреплённая ревизия и `data/wands/raw/` + `data/wands/processed/`
  (см. `README.md`, раздел «Данные WANDS»).
- Служебные даты RetailRocket: train `2015-08-03/10/17`, validation
  `2015-08-24` (ранее использована), test `2015-09-07` зарезервирован и
  отклоняется загрузчиком. Test-части WANDS и RetailRocket закрыты.

## 3. Основные команды

```powershell
# WANDS: сквозной поиск и бенчмарки
python -m main --config configs/wands_search.yaml --stage all
python -m main --config configs/wands_hybrid.yaml --stage all
python -m main --config configs/wands_rerank.yaml --stage all

# RetailRocket: срез (этап 11), затем персональные стадии
python -m main --config configs/retailrocket_personal.yaml --stage prepare
python -m main --config configs/personal_train_v2.yaml --stage all

# Сравнение готовых цепочек (13a), Optuna ALS (13b), анализ (14)
python -m main --config configs/benchmark_bc.yaml --stage compare
python -m main --config configs/personal_optuna_als.yaml --stage optuna
python -m main --config configs/personal_analysis.yaml --stage analyze

# API и Docker
python -m main --config configs/personal_api.yaml --stage serve
docker compose up -d personal-api
```

Новые запуски всегда получают новый `run_id`; старые каталоги `outputs/`
не перезаписываются. Промежуточные стадии `personal` можно запускать по
отдельности (`prepare`, `als`, `retrieve`, `features`, `rank`, `apply`,
`evaluate`); после изменений выполняйте `evaluate` заново.

## 4. Где смотреть результаты

- `outputs/retailrocket/{personal|item}/{full|debug}/{run_id}/` — срезы и кандидаты этапа 11.
- `outputs/personal/{full|debug}/{run_id}/{дата}_{split}/` — ALS, признаки, модель,
  `ranked_candidates.parquet`, `summary.json`, `per_request.parquet`, `metadata.json`.
- `outputs/compare/{run_id}/` — `summary.csv`, `comparisons.json`, `per_request.parquet`,
  `manifest.json`, `report.md`.
- `outputs/optuna/{run_id}/` — `experiment.json`, `trials.csv`, `report.md`, `manifest.json`.
- `outputs/analysis/{run_id}/` — расширенные метрики, SHAP, ошибки, инференс-проверка.
