# Ranking Pipeline

Пайплайн для сравнения способов отбора кандидатов и ранжирования для новой задачи:
воспроизводимая выдача, отбор решений для пилота и таблица изменений качества,
времени и памяти относительно простого baseline.

Текущее состояние — этап 01: чистое окружение, конфиг, seed и групповой
smoke-тест обучения ранжировщика на CPU.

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

Ожидаемый результат:

```text
Python version: 3.11.x ...
seed=42
debug=False
```

## Тесты

```powershell
python -m pytest -q
```

Проверки этапа 01: загрузка и валидация `config.yaml` (типы и диапазон seed,
тип debug), воспроизводимость seed для Python и NumPy, обучение `CatBoostRanker`
с группировкой на CPU и конечность/воспроизводимость прогнозов.
Тесты не скачивают датасеты и веса моделей.
