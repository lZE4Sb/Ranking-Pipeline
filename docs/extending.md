# Как расширять пайплайн

## Новый профиль/стадия

1. Добавьте отдельный корневой раздел конфига (например, `personal_...`) и
   изолируйте его в `main.py::_validate_...`: профиль не должен смешиваться с
   другими (`_require(other not in root)`).
2. Опишите валидацию полей, путей, `run_id` (безопасный путь без `..`) и дат
   (`parse_cutoff` отклоняет test).
3. Зарегистрируйте ветку в `load_config` и `main()`; новую стадию добавьте в
   `parse_args.choices` и проверяйте допустимый набор `--stage`.
4. Публикуйте результаты только через staging-каталог + rename; проверяйте
   существование `output_dir` и не перезаписывайте старые запуски.
5. Пишите `manifest.json`/`metadata.json` с версиями кода/пакетов, таймингами,
   `test_used=false` и checksum входов/выходов.

## Новый источник/признак personal

- Источник добавляйте в `src/personal/pipeline.py` (или отдельный модуль) с
  явными колонками `origin`, `source_rank`, `score_type`, `fallback_reason`;
  оценки разных шкал не смешивайте.
- Для нового признака зарегистрируйте схему в `src/features.py`
  (`FEATURE_SCHEMAS`/`SCHEMA_BY_VERSION`) и передавайте `feature_schema_version`
  в `extract_feature_matrix`, `prepare_training_set`, `fit/predict` и
  `save/load_ranker_run`.
- Не пропускайте `judgments` в ALS/retrieve/features/apply; метки соединяйте
  строго по `(request_id, item_id)` и проверяйте совпадение ключей.

## Новая метрика

- Общие протоколы (`full_catalog`/`judged_pool`) — в `src/metrics.py`.
- Personal-расширения (NDCG с гейнами 1/2/3, Precision, MAP, novelty) — в
  `src/personal/extended_metrics.py`; новая метрика должна возвращать
  per-request `value`/`status` и макросреднее только по `scored`.
- Парные сравнения: 10000 bootstrap, seed 42; для personal сохраняйте
  согласованность с `verify_12`-процедурой, для WANDS — с
  `percentile_bootstrap_paired`.

## Новый вариант/ручная правка

- Ручная правка кандидатов/модели оформляется отдельным запуском с
  `parent_run_id`, `changed_table_sha256` и `change_reason` (см. контракт 13a в
  `src/compare/pipeline.py`).
- Для personal переиспользование неизменных стадий задаётся `personal.reuse_from`
  (ALS/retrieve/features должны совпадать по конфигу и checksum); зависимые
  `rank/apply/evaluate` пересчитываются.

## Обязательные проверки

- Синтетические тесты на границы (окна, пустой каталог, неизвестный ID, дубли,
  равные скоры, подмену файла).
- Проверка отсутствия утечки test/validation и чтения judgments не на своём этапе.
- Полный `pytest -q`, `pip check`, `git diff --check`, при необходимости
  контейнерный прогон (см. `docs/docker.md`).
