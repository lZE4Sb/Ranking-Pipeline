# Ranking Pipeline

Пайплайн для сравнения способов отбора кандидатов и ранжирования для новой задачи:
воспроизводимая выдача, отбор решений для пилота и таблица изменений качества,
времени и памяти относительно простого baseline.

Текущее состояние — этапы 01–02: окружение, конфиг и seed, групповой
smoke-тест ранжировщика на CPU, контракты таблиц, синтетические фикстуры и
разбиение запросов без разрыва групп.

## Требования

- Windows x64
- Python 3.11
- [conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/windows.html)

## Файлы окружения

- `environment.yml` — основное описание среды (conda): пакеты без жёстких
  версий, удобно для создания окружения с нуля.
- `conda-explicit-win64.txt` — точный снимок проверенного окружения Windows x64
  (`conda list --explicit --name ranking_env`). Привязан к платформе; для
  побайтового повторения версий:
  `conda create --name ranking_env --file conda-explicit-win64.txt`.
- `pyproject.toml` — минимальные зависимости кода и метаданные проекта;
  не задаёт менеджер окружения.

## Установка

Все команды выполняются из корня репозитория. Окружение создаётся один раз из
`environment.yml`:

```powershell
conda env create -f environment.yml
conda activate ranking_env
```

## Запуск

```powershell
python -m main
```

Запуск на синтетике валидирует таблицы, строит разбиения запросов и печатает
сводку по сплитам (число запросов, кандидатов, оценок, пустых выдач и
положительных пар вне кандидатов), а также пример пустой выдачи с известной
положительной оценкой. Здесь `missed_positives` — общая диагностика по
`label > 0`; порог конкретной метрики задаётся отдельно.

```text
Python version: 3.11.x ...
seed=42
debug=False
synthetic split summary:
  train: requests=... candidates=... judgments=... empty_outputs=... missed_positives=...
  validation: ...
  test: ...
example empty output with positive judgment: request_id=r3 split=... positive_items=['i10']
```

При `general.debug: true` отладочный режим оставляет целые группы внутри каждого
сплита (`data.split.debug_fraction`).

## Конфиг (`config.yaml`)

- `general.seed` — целое в `[0, 2**32)` для `numpy.random.seed`;
- `general.debug` — включает отладочный режим;
- `data.adapter`, `data.task` — источник и профиль (`search`, `provided`, `personal`, `item`);
- `data.labels` — допустимые метки и их числовые значения;
- `data.split` — доли train/validation/test (сумма 1) и `debug_fraction` из `(0, 1]`.

## Тесты

```powershell
python -m pytest -q
```

Проверки: валидация `config.yaml`, воспроизводимость seed, обучение
`CatBoostRanker` с группировкой на CPU и конечность прогнозов, контракты
таблиц и синтетические edge-cases, детерминизм разбиений, неизменность групп
в debug-режиме и защита истории от событий на/после `as_of`.
Тесты не скачивают датасеты и веса моделей.
