# Сквозной tutorial

Пример повторяет путь от временного среза RetailRocket до API/анализа. Используются
только train-даты 2015-08-03/10/17; test закрыт.

## 1. Подготовить срезы RetailRocket (этап 11)

```powershell
# для каждой train-даты создайте копию configs/retailrocket_personal.yaml
# с нужными cutoff_utc/run_id и выполните prepare
python -m main --config configs/retailrocket_personal.yaml --stage prepare
```

В `outputs/retailrocket/personal/full/{run_id}/` появятся
`history_events.parquet`, `catalog.parquet`, `requests.parquet`,
`judgments.parquet`, `metadata.json` с checksum.

## 2. Персональные стадии (12a/12b)

```powershell
python -m main --config configs/personal_train_v2.yaml --stage all
```

Стадии `prepare → als → retrieve → features → rank → apply → evaluate` создадут
ALS-снимки, кандидатов (`pop`, `recent_then_pop`, `novel_only_pop`, `als`,
`hybrid`, `novel_als`), признаки `personal_v1`, модель CatBoost и `ranked_candidates`.
`summary.json` содержит метрики, подгруппы и парные интервалы.

## 3. Сравнение B/C (13a)

```powershell
python -m main --config configs/benchmark_bc.yaml --stage compare
```

Сравнивает `recent_then_pop → hybrid → hybrid_ranked` на personal и
`BM25 → dense → dense+CE20` на WANDS; читает сохранённые артефакты, проверяет
хеши и фиксированный состав списков, пишет `report.md`/`comparisons.json`.

## 4. Optuna ALS (13b)

```powershell
python -m main --config configs/personal_optuna_als.yaml --stage optuna
```

Ограниченный поиск (6 trials + baseline) на debug train-срезах; objective —
среднее `hybrid` Recall@100 по 10.08/17.08. Результат: `experiment.json`,
`trials.csv`, `report.md`.

## 5. Финальный train и анализ (14)

```powershell
python -m main --config configs/personal_train_v3.yaml --stage all
python -m main --config configs/personal_analysis.yaml --stage analyze
```

`personal_train_v3` использует выбранные ALS-параметры (`factors=64`,
`regularization=0.0779014312627624`, `iterations=15`). Анализ считает
NDCG/Precision/MAP/novelty, SHAP, ошибки и проверяет инференс без fit/judgments.

## 6. API и Docker (15–16)

```powershell
python -m main --config configs/personal_api.yaml --stage serve
# или
docker compose up -d personal-api
# GET http://127.0.0.1:8000/health
# POST /rank {"request_ids": ["..."]}
docker compose run --rm --no-deps personal-api-test
docker compose down
```

## Что проверить после каждого шага

- `test_used=false` в `metadata.json`/`manifest.json`;
- старые `run_id` не изменились (новые пути с новыми id);
- `python -m pytest -q` проходит (на текущем HEAD — 247 passed);
- `python -m pip check` и `git diff --check` чисты.
