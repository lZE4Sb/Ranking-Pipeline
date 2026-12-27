# Воспроизводимость и протокол

## Замороженные правила

1. **Test закрыт.** WANDS test и RetailRocket test (`2015-09-07` и позже) не
   читаются и не оцениваются; `load_events_slice`/`parse_cutoff` отклоняют даты
   test. Флаг `test_used=false` обязателен во всех metadata.
2. **Validation 2015-08-24** уже использовалась для первичной оценки; повторный
   подбор по ней запрещён. В запусках она помечается `previously_used=true`.
3. **Подбор параметров** в 13b шёл только на debug train-срезах 03/10/17
   (seed=42, полная история и индекс). Validation/test не участвовали.
4. **Срезы 11-fix** переиспользуются без пересборки; новые запуски получают новый
   `run_id`, старые артефакты не перезаписываются.

## Контрольные суммы и происхождение

- Срезы этапа 11 хранят `prepare_checksums` для `history_events.parquet`,
  `catalog.parquet`, `requests.parquet`, `judgments.parquet`; personal-запуск
  проверяет их при чтении и хранит `judgments_sha256` только из metadata, а файл
  целей читает только перед `rank`/`evaluate`.
- Personal формат 2 ведёт `artifact_checksums` по всем файлам запуска и
  `evaluation.reports` по `summary.json`/`metrics.json`/`per_request.parquet`.
- `compare` дополнительно снимает SHA-256 всех входных файлов до/после чтения и
  отклоняет запуск при изменении; `manifest.inputs_unchanged` отражает фактическую
  проверку.
- Optuna-эксперимент и анализ не переобучают модель и сохраняют версии кода/пакетов,
  хеши входов/выходов.

## Воспроизведение этапов 12–14

```powershell
# 12a/12b/12-fix: новый train-профиль на срезах 11-fix
python -m main --config configs/personal_train_v2.yaml --stage all

# 13a: B/C-сравнение готовых train-артефактов (без импорта тяжёлых моделей)
python -m main --config configs/benchmark_bc.yaml --stage compare

# 13b: ограниченный Optuna ALS (6 trials, timeout 1200 с) на debug-срезах
python -m main --config configs/personal_optuna_als.yaml --stage optuna

# 14: полный train с выбранными ALS 64/0.0779/15, затем анализ
python -m main --config configs/personal_train_v3.yaml --stage all
python -m main --config configs/personal_analysis.yaml --stage analyze
```

## Проверка качества

Полный набор тестов:

```powershell
python -m pytest -q
python -m pip check
```

Ожидаемый результат на текущем HEAD: **247 passed** (предупреждения — только
deprecation из `shap==0.46.0` и Starlette TestClient). В контейнере:

```powershell
docker compose build personal-api personal-api-test
docker compose run --rm --no-deps personal-api-test  # 247 passed
```

## Особенности платформы

- ALS-факторы и скоры на Windows/Linux могут немного различаться из-за
  BLAS/threadpool; в пайплайне BLAS ограничен одним потоком внутри расчёта ALS.
  На train 10.08 из-за этого возможны малые отличия ALS top-10 от Linux-пилота;
  ID/порядок кандидатов внутри одного набора факторов проверяются точно.
- Пути в metadata, созданных на Windows, содержат `\`; reader/inference/analysis
  нормализуют их в `/` для Linux/Docker.
- SHAP `0.46.0` совместим с NumPy 1.26.4; не обновляйте NumPy до 2.x без проверки
  CatBoost.
