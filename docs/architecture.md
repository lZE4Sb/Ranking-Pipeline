# Архитектура и контракты

## Пакеты

| Модуль | Назначение |
|---|---|
| `src/retailrocket/` | временные срезы RetailRocket A/C, источники 11b, оценка, sample |
| `src/personal/` | ALS/гибрид/ранжирование personal (12–14), Optuna, анализ, API |
| `src/compare/` | чтение сохранённых артефактов personal/WANDS и B/C-сравнение (13a) |
| `src/ranking.py`, `src/features.py` | CatBoostRanker и схемы признаков (`query_title_overlap_v1/v2`, `personal_v1`) |
| `src/benchmark/`, `src/hybrid/`, `src/rerank/`, `src/policies/` | WANDS benchmark/гибрид/rerank/политики |
| `src/metrics.py` | базовые метрики и протоколы (`full_catalog`, `judged_pool`) |

## Personal-пайплайн (формат 2)

Стадии CLI (`--stage`): `prepare`, `als`, `retrieve`, `features`, `rank`,
`apply`, `evaluate`, `all`; плюс отдельные профили `compare`, `optuna`,
`analyze`, `serve`.

1. `prepare` — проверяет список срезов 11-fix, даты/сплиты/checksum; пишет
   `metadata.json` (`format_version=2`, `test_used=false`, snapshot конфига).
2. `als` — обучает `AlternatingLeastSquares` (factors, regularization, alpha,
   iterations, random_state, use_cg, num_threads; BLAS=1) на `history_events`
   и сохраняет факторы/словари/CSR.
3. `retrieve` — строит кандидатов: `pop`, `recent_then_pop`, `novel_only_pop`,
   `als`, `hybrid`, `novel_als`. Гибрид: до 100 recent, до 50 новых ALS, добор
   pop; 100 уникальных товаров; неизвестный/нулевой пользователь → pop fallback.
4. `features` — 11 признаков `personal_v1` на всех запросах по hybrid-кандидатам;
   `judgments.parquet` не читается.
5. `rank` — обучает CatBoostRanker (QuerySoftMax, 100 итераций, depth 6, lr 0.1)
   на всех кандидатах информативных групп предыдущих train-окон; сохраняет
   `ranker/` с checksum.
6. `apply` — пересортировывает ту же сотню (score desc, более ранний
   `hybrid_rank`, затем `item_id`) и сохраняет `ranked_candidates.parquet`.
7. `evaluate` — считает Recall@10/100, MRR@10, подгруппы, парный bootstrap
   (10000, seed 42) и проверяет суммы/исключения.

`personal.reuse_from` позволяет переиспользовать `als/retrieve/features` из
parent-запуска при совпадении конфигурации и срезов; проверяются SHA-256 и
provenance, новый `run_id` получает свой `rank/apply/evaluate`.

## Сравнение 13a

`configs/benchmark_bc.yaml` задаёт именованные цепочки и пары. Reader проверяет
хеши/версии/сплиты/бюджет/протоколы/полноту ключей, WANDS 08↔09, stale-отчёты и
фиксированный состав списка. Выходы: `summary.csv`, `comparisons.json`,
`per_request.parquet`, `manifest.json`, `report.md`; публикация только после
успешной валидации. Personal сравнивается только по своим train-протоколам
(`main`/`novel`), WANDS — по `full_catalog`; общий рейтинг поиска и
рекомендаций не строится.

## Анализ и инференс 14–15

- `src/personal/inference.py::PersonalInferencePack` — загрузка ALS/ranker/схемы
  без fit и без `judgments.parquet`, построение ranked-выдачи.
- `src/personal/extended_metrics.py` — NDCG@10/100 (гейны `2^label−1`),
  Precision@10, MAP@100, coverage, novelty, novel_item_share.
- `src/personal/analysis.py` — отчёт по train-запуску: метрики, парные
  интервалы, SHAP `TreeExplainer`, анализ ошибок, проверка инференса.
- `src/personal/api.py` — FastAPI `/health` и `/rank` поверх pack.

## Checksum/provenance

Каждый этап пишет `artifact_checksums` и не перезаписывает старые каталоги;
повторный `evaluate`/`apply` проверяет неизменность входов. `metadata.json`
содержит версии кода/пакетов, тайминги, `peak_memory_bytes` и `test_used=false`.
