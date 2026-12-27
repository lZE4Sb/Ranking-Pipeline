# Onboarding для агента

## Порядок чтения

1. `README.md` — обзор и история этапов.
2. `docs/quickstart.md` — окружение и данные.
3. `docs/architecture.md` — модули и стадии.
4. `docs/reproducibility.md` — замороженные правила и проверки.
5. `docs/api.md`, `docs/docker.md` — эксплуатация.
6. `docs/extending.md`, `docs/tutorial.md` — как расширять и повторить сквозной сценарий.

## Жёсткие правила

- **Test закрыт**: WANDS test и RetailRocket test (`2015-09-07` и позже) не
  открывать; validation `2015-08-24` не использовать для подбора.
- Не коммитить `data/`, `outputs/`, `notebooks/`, локальные `*.patch`/`*.zip`.
- Старые запуски не перезаписывать: новый запуск → новый `run_id`.
- Комментарии/документация — на русском; стиль коммитов — как в `git log`
  (`feat:`, `fix:`, `docs:`), один этап — один коммит.
- Перед `rank`/`evaluate` помнить: `judgments.parquet` читается только там;
  ALS/retrieve/features/apply должны работать без файла целей.
- Все изменения сопровождать тестами и проверкой `python -m pytest -q`,
  `python -m pip check`, `git diff --check`.

## Чек-лист перед сдачей этапа

1. Прочитать задание и затронутые модули/конфиги.
2. Проверить контракты: `test_used=false`, checksum/provenance, отсутствие
   записи в чужие каталоги.
3. Запустить целевые тесты, затем полный `pytest`.
4. Обновить документацию (`README.md`/`docs/`), если менялись CLI/конфиги.
5. Сделать коммит, сформировать патч (`git diff --binary --output=... BASE HEAD`),
   проверить `git apply --check --reverse`, приложить отчёт и артефакты.
6. Остановиться на точке ревью; не начинать следующий этап без решения.

## Полезные команды

```powershell
python -m pytest -q
python -m main --config configs/personal_train_v2.yaml --stage all
python -m main --config configs/benchmark_bc.yaml --stage compare
python -m main --config configs/personal_optuna_als.yaml --stage optuna
python -m main --config configs/personal_analysis.yaml --stage analyze
python -m main --config configs/personal_api.yaml --stage serve
```

## Частые ошибки

- `FileNotFoundError` пути с `\` в Linux/Docker — проверьте нормализацию путей
  (`replace("\\", "/")`) в reader/inference/analysis.
- `libgomp.so.1` в контейнере — нужен пакет `libgomp1` в образе.
- `numpy>=2` после установки `shap` — откатить `numpy==1.26.4`, ставить
  `shap==0.46.0`.
- MKL warning/долгий ALS — BLAS должен быть ограничен одним потоком внутри ALS.
- «stale report»/checksum mismatch — не переписывать входные артефакты; делайте
  новый запуск или обновляйте checksum только в тестовой копии.
