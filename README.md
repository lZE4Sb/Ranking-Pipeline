# Ranking Pipeline

Пайплайн для сравнения способов отбора кандидатов и ранжирования для новой задачи:
воспроизводимая выдача, отбор решений для пилота и таблица изменений качества,
времени и памяти относительно простого baseline.

Текущее состояние — этапы 01–16: WANDS-поиск и бенчмарки, RetailRocket
временные срезы и персональные рекомендации (`ALS`/гибрид/CatBoost),
сравнение готовых цепочек B/C, ограниченный Optuna ALS, финальный анализ
(расширенные метрики, SHAP, ошибки, инференс), FastAPI-инференс и Docker (CPU).

## Документация

- [`docs/quickstart.md`](docs/quickstart.md) — окружение, данные и основные команды.
- [`docs/reproducibility.md`](docs/reproducibility.md) — замороженный протокол, checksum и проверки.
- [`docs/architecture.md`](docs/architecture.md) — модули, стадии и контракты.
- [`docs/api.md`](docs/api.md) — HTTP-инференс `/health`, `/rank`.
- [`docs/docker.md`](docs/docker.md) — Docker CPU и контейнерные тесты.
- [`docs/onboarding.md`](docs/onboarding.md) — чек-лист агента и правила работы.
- [`docs/extending.md`](docs/extending.md) — как добавлять источники/стадии/метрики.
- [`docs/tutorial.md`](docs/tutorial.md) — сквозной пример от среза до API и анализа.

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

## Данные WANDS

Используется закреплённая ревизия Wayfair WANDS
`3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5`
(описание и цитирование:
[WANDS README](https://github.com/wayfair/WANDS/blob/3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5/README.md)).

Исходные TSV-файлы (`query.csv`, `product.csv`, `label.csv`) лежат локально в
`data/wands/raw/`, очищенные таблицы и разбиение — в `data/wands/processed/`;
каталоги `data/` и `outputs/` в Git не коммитятся. Загрузка выполняется отдельной
командой, без обращения к сети в тестах и обычном запуске:

```powershell
$rev = "3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5"
$dir = "data/wands/raw"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
foreach ($file in "query.csv", "product.csv", "label.csv") {
    $out = Join-Path $dir $file
    if (-not (Test-Path $out)) {
        Invoke-WebRequest -Uri "https://raw.githubusercontent.com/wayfair/WANDS/$rev/dataset/$file" -OutFile $out
    }
    Get-FileHash -Path $out -Algorithm SHA256
}
```

## Установка

Все команды выполняются из корня репозитория. Окружение создаётся один раз из
`environment.yml`:

```powershell
conda env create -f environment.yml
conda activate ranking_env
```

Для открытия VS Code через `start.bat` можно задать путь к `activate.bat`
переменной `RANKING_CONDA_ACTIVATE`; без неё используется
`conda activate ranking_env` (conda должна быть в PATH).

Зависимость поиска `bm25s==0.3.17` — отдельная опциональная группа `search`
в `pyproject.toml`. Она ставится через pip и не входит в conda-снимок
`conda-explicit-win64.txt`; после создания окружения из `environment.yml` или
восстановления из снимка выполните:

```powershell
python -m pip install bm25s==0.3.17
python -m pip check
```

Старые профили (синтетика, WANDS-ранжировщик) не требуют `bm25s` при импорте.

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
baseline summary:
  train | constant | k=2 | recall=... mrr=... judged=... ndcg=...
  ...
```

При `general.debug: true` отладочный режим оставляет целые группы внутри каждого
сплита (`data.split.debug_fraction`).

Профиль WANDS (после локальной загрузки исходников, см. раздел «Данные WANDS»):

```powershell
python -m main --config configs/wands.yaml
python -m main --config configs/wands.yaml --debug
```

Полный запуск фиксирует `data/wands/processed/request_splits.parquet` и
`manifest.json`; `--debug` отбирает целые группы из сохранённых сплитов в памяти,
оставляет полный каталог и не перезаписывает полные артефакты. Профиль WANDS
запускает только `judged_pool` на validation (без Recall/MRR/Judged и без оценки
test); сводка и результаты по запросам сохраняются в `outputs/wands/`
(для debug — `outputs/wands/debug/`). Формат `validation_baselines_summary.json`
изменён на объект `{"metadata": ..., "records": [...]}`; `records` — прежний
список результатов (для загрузчиков это изменение формата).
EDA: `reports/wands_eda.md`, эталонные числа: `reports/wands_reference.json`.

Обучение первого ранжировщика (CatBoostRanker, QuerySoftMax) на WANDS:

```powershell
python -m main --config configs/wands_ranker.yaml
python -m main --config configs/wands_ranker.yaml --debug
```

Модель обучается только на train (с исключением одноуровневых групп при
`model.drop_constant_train_groups: true`), оценивается через `judged_pool` на
validation; test не оценивается и не перезаписывается. Артефакты запуска
сохраняются в `outputs/wands/ranker/full/` (debug — `outputs/wands/ranker/debug/`):
`model.cbm`, `feature_schema.json`, `config.yaml`, `metadata.json`,
`predictions.parquet`, `summary.json`, `per_request.parquet`.
В `metadata.json` записываются SHA256 файлов `model.cbm`, `feature_schema.json`
и `config.yaml`; при загрузке они проверяются, а упорядоченные имена признаков
сверяются между схемой, metadata и моделью.

## Поисковый профиль WANDS (BM25 → CatBoost)

```powershell
python -m main --config configs/wands_search.yaml
python -m main --config configs/wands_search.yaml --debug
python -m main --config configs/wands_search.yaml --stage retrieve
python -m main --config configs/wands_search.yaml --stage rank
python -m main --config configs/wands_search.yaml --stage evaluate
```

Выходы сохраняются в `outputs/wands/search/{full,debug}/`: `requests.parquet`,
`catalog_texts.parquet`, `candidates.parquet` (top-K BM25, K=`retrieval.k`),
`scores.parquet` (исходный `source_rank` и новый `ranker_rank`),
`top{L}_bm25.parquet`, `top{L}_ranked.parquet` (L=`search.top_k`), `config.yaml`,
`metadata.json` и отдельные отчёты `judged_pool/{summary.json,per_request.parquet}`
и `full_catalog/{summary.json,per_request.parquet}`. Для профиля 100/10 это
`top10_*`. Стадия `rank` читает сохранённые пары/тексты и артефакт ранкера, не
строит индекс и не использует разметку или обучение; входные файлы проверяются
по SHA256 из metadata. У training (`configs/wands_ranker.yaml`) профили
разделены: `search` и `model` в одном конфиге запрещены.

В `full_catalog/summary.json` блок `recall_analysis` привязан к бюджету
кандидатов K=`retrieval.k` и финальной глубине L=`search.top_k`: поля
`candidate_budget`, `final_k`, `recall_at_budget_*`, `recall_at_final_k_*`
(для 100/10 дополнительно сохранены прежние имена `recall100_*`/`recall10_*`).
`search_query(cfg, "...")` для новой фразы при отсутствии кеша читает только
каталог (`product.csv`); при явно переданном `catalog` исходники не требуются.

Смена `search.top_k` требует повторного `rank`, затем `evaluate`: `evaluate`
проверяет, что опубликованная выдача соответствует текущему `top_k`, а
`evaluation_id` включает финальную глубину. Стадия `all` выполняет всю цепочку
во временном каталоге и публикует результат только после успешной оценки;
при ошибке прежние файлы и отчёты сохраняются. Публикация атомарна с откатом
обработанных ошибок файловой системы и рассчитана на одного писателя на
каталог; неучтённые файлы и пользовательские `runs/` не перезаписываются,
для параллельных серий используйте отдельные каталоги.

## Эксперимент признаков v1/v2 (07a)

```powershell
python -m main --config configs/wands_features.yaml
python -m main --config configs/wands_features.yaml --stage rank
```

`configs/wands_features.yaml` использует те же данные, split, кандидаты 100/10,
порог Exact (`min_label: 2`) и параметры CatBoost, что и профиль 05. Схема v1 —
шесть прежних признаков (`overlap`, `query_coverage`, `title_coverage`,
`jaccard`, `n_query`, `n_title`); v2 добавляет последним `bm25_score: Float32`.
Для всех размеченных train/validation пар `bm25_score` считается через
`score_pairs` полного индекса (включая нули), для кандидатов используется
согласованный `source_score`; для голых пар v2 без проверенного score или
индекса выдаётся ошибка (подстановка нуля запрещена).

Выходы: `outputs/wands/features/{full,debug}/lexical_v1_v2/` — `v1/` и `v2/`
с `model.cbm`, `feature_schema.json`, `metadata.json`, `config.yaml`,
`predictions_judged_pool.parquet`, `predictions_candidates.parquet`;
отдельные отчёты `judged_pool/`, `full_catalog/`, `differences_per_request.parquet`,
`comparison_summary.json`, `metadata.json`. Стадия `rank` повторяет прогнозы и
отчёты по сохранённым кандидатам, текстам, исходным BM25-баллам и моделям без
индекса и обучения; схема, токенизация, каталог и настройки BM25 сверяются.
Test не оценивается. По пилоту v2 не улучшает v1, поэтому штатный профиль v1
и BM25 для сквозного поиска не меняются.

## Benchmark A (07b): пять моделей на общих групповых фолдах

Дополнительные зависимости профиля `benchmark` (pip, отдельно от core/search):

```powershell
python -m pip install lightgbm==4.7.0 scikit-learn==1.9.1 mlflow==3.19.0 psutil==7.2.2
python -m pip check
```

Перед первым запуском проверьте `benchmark.validation_reference_artifact`.
Нужен каталог v1 с QuerySoftMax из 07a для тех же данных, разбиения и режима
full/debug. При смене run_id укажите фактический путь. Для автономной проверки
без сравнения с прежней моделью допустимо значение `null`.
Фиксированному варианту PairLogit соответствует лимит 5000. Глубина
`benchmark.top_k` должна входить в `metrics.ks`.

Формат 2 сохраняет полный список запросов validation и контрольные суммы
входов повторной оценки. Для запусков формата 1 сохраните старый каталог,
выберите свободный `benchmark.run_id` и выполните `all` заново. Для
`evaluate` используйте тот же профиль. Исходные TSV, модели и индекс при
пересчёте не нужны.

Запуск и повторная оценка из сохранённых прогнозов (без fit и индекса):

```powershell
python -m main --config configs/wands_benchmark.yaml
python -m main --config configs/wands_benchmark.yaml --stage evaluate
```

`configs/wands_benchmark.yaml` фиксирует только train (288 запросов, три
групповых фолда по нормализованному `query_text.strip().lower()`, seed 42),
BM25-кандидатов 100/10, схему признаков v1 и пять моделей: CatBoostRegressor
RMSE, CatBoostRanker QuerySoftMax, CatBoostRanker PairLogit с `max_pairs=5000`,
LGBMRanker `rank_xendcg` и `lambdarank`. Одноуровневые группы удаляются только
из обучающей части каждого фолда; OOF-метрики считаются поверх объединённых
запросов (не усреднением фолдов), в `judged_pool` и `full_catalog`, с парным
bootstrap (10 000 повторов, seed 42) против BM25 и QuerySoftMax.

Выходы: `outputs/wands/benchmark/full/benchmark_a/` — `folds.parquet`,
`oof_summary.json`, `oof_table.parquet`, `oof_per_request.parquet`,
`fold_results.json`, `bootstrap.json`, `predictions/`, `models/` (модели фолдов),
`final_models/` (переобученные модели), `validation/` (явно помечен ранее использованный
срез, test закрыт), `metadata.json` с версиями, хешами, таймингами и пиковой
памятью. MLflow пишет в локальное хранилище из конфига (`sqlite:///mlflow.db`,
артефакты в `mlartifacts/`), родительский запуск серии и дочерние по методам.
Старые профили 01–07a не требуют пакетов benchmark при импорте; профиль поиска
по умолчанию не меняется.

Независимый вызов для новой фразы и для внешней таблицы пар:

```python
import polars as pl
from main import load_config
from src.search import rank_custom_candidates, rank_new_pairs, search_query

cfg = load_config("configs/wands_search.yaml")
top = search_query(cfg, "rug for teen room", top_k=10)  # без judgments
keys = pl.DataFrame({"request_id": ["r1"], "item_id": ["30305"]})
scores = rank_new_pairs(cfg, keys)  # без label
# явно изменённые кандидаты — новый запуск со своим run_id
# rank_custom_candidates(cfg, candidates, requests, catalog, run_id="custom-1")
```

## Гибридный поиск (08): dense BGE + FAISS и RRF

Зависимости разделены: точный поиск по готовым векторам требует только
`faiss-cpu==1.16.1`, генерация — `torch==2.16.0` (CPU) и
`sentence-transformers==6.3.0`; для профиля hybrid установите оба набора
(extras `dense`, `embeddings`, `hybrid` в `pyproject.toml`):

```powershell
# Вариант установки для CPU
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
python -m pip install bm25s==0.3.17 faiss-cpu==1.16.1 sentence-transformers==6.3.0
python -m pip check
```

`configs/wands_hybrid.yaml` фиксирует BGE `BAAI/bge-small-en-v1.5` с ревизией
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, размерность 384, префикс запроса
`Represent this sentence for searching relevant passages: `, батч 32, FP32,
усечение 512; кодируются только `query_text` (с префиксом один раз) и `title`
каталога, без меток и без test. Кеш векторов разделён по роли, модели, ревизии,
ID, текстам и параметрам (`data/wands/hybrid/cache`); модель кешируется в
`data/wands/hf_cache`. Режим `dense.mode: import` читает готовые Parquet
`request_id/vector` и `item_id/vector` (L2-нормировка и проверки выполняются
пайплайном) и не требует Torch или сети.

Перед первым запуском проверьте `hybrid.benchmark_dir`: это каталог train-запуска
07b для точной сверки BM25 на train (для 07b формата 2 подойдёт
`outputs/wands/benchmark/full/benchmark_a_checked_01`); допустимо `null`, тогда
сверка пропускается. Для нового опыта с изменёнными входами выберите новый
`hybrid.run_id`; занятый каталог не заменяется. `hybrid.source_run_id` можно
указать для ссылки на исходный запуск.

Кеш векторов v2 сверяет SHA-256 содержимого Parquet до чтения.
При первом запуске generate после обновления векторы будут рассчитаны заново
в новых файлах. Старые запуски сохраняются. Для evaluate по-прежнему хватает
сохранённых таблиц. При ошибке контрольной суммы используйте отдельный
dense.cache_dir и новый run_id. Профиль 08 измеряет Exact при min_label=2.

Выберите all или последовательность стадий с отдельным свободным run_id.
Повторная оценка выполняется без модели, FAISS, индекса и сети.

```powershell
python -m main --config configs/wands_hybrid.yaml                 # all
python -m main --config configs/wands_hybrid.yaml --stage generate
python -m main --config configs/wands_hybrid.yaml --stage retrieve
python -m main --config configs/wands_hybrid.yaml --stage fusion
python -m main --config configs/wands_hybrid.yaml --stage evaluate
```

Выходы: `outputs/wands/hybrid/{full,debug}/{run_id}/` — `requests_{train,validation}.parquet`,
`catalog_texts.parquet`, `judgments_{train,validation}.parquet`, `metadata.json`
(конфиг, версии, split_id, хеши входов, происхождение векторов, контрольные
суммы, тайминги, пиковая RAM), `config.yaml`, независимые выдачи
`bm25_*.parquet` и `dense_*.parquet`, объединения `rrf_union_*.parquet` с
исходными рангами/баллами обоих источников и полным RRF-рангом, top-100
`rrf_*.parquet`, диагностический `rrf_50_50_*.parquet` (50+50 входных пар на
train), `train_summary.json`, `train_table.parquet`, `train_per_request.parquet`,
`train_bootstrap.json` и `validation/` с явной пометкой `previously_used: true`
(`test_used: false`). Сравнение идёт только по `full_catalog` (Recall/MRR по
известным Exact, Judged@10/@100; `judged_pool` на обрезанных выдачах не
считается), paired bootstrap — 10 000 повторов, seed 42. `evaluate` проверяет
контрольные суммы входов и выдач до публикации; повторный `fusion`/`evaluate`
не меняет сохранённые списки.

Независимая сверка против BM25 из 07b и эталонного RRF:

```powershell
python verify_08.py outputs/wands/benchmark/full/benchmark_a_checked_01 `
  --dense outputs/wands/hybrid/full/bge_bm25_rrf_01/dense_train.parquet `
  --rrf outputs/wands/hybrid/full/bge_bm25_rrf_01/rrf_train.parquet
```

Старые профили 01–07b не импортируют faiss/torch/sentence-transformers и не
меняют профиль поиска по умолчанию (BM25); test остаётся закрытым.

## Cross-Encoder reranking (09): перестановка головы сохранённых выдач

Профиль `configs/wands_rerank.yaml` читает завершённый запуск 08 и профиль 07b
с BM25 `judged_pool`. Модель — `cross-encoder/ms-marco-MiniLM-L6-v2` с ревизией
`233902d25c440f23af6f7d6e94d2946bac0bee0a`, один сырой логит на пару
`(query_text, title)` без префикса BGE, FP32, `max_length=128`, padding по
батчу, `truncation=True`, eval/inference mode. На CPU используется батч 32;
для CUDA нужна совместимая сборка Torch и отдельная проверка драйвера.
Перед запуском проверьте `rerank.hybrid_run` (завершённый запуск 08) и
`rerank.judged_pool_benchmark_run` (07b; для debug допустимо `null`).
Test не кодируется и не оценивается.

По умолчанию профиль 09 запускает только train. После фиксации решения
сделайте копию с новым run_id, splits=[validation] и выбранными источниками.
Для точного сравнения глубин в отчёте о задержке учитывайте поле source.
Один замер на RRF не даёт задержку dense или всей поисковой системы.

Новые запуски имеют формат 2. Сырые оценки всех протоколов хранятся
в scores.parquet. В таблицах выдачи ce_logit заполнен только для позиций,
которые эта модель действительно переставляла (was_reranked=true).
В контроле и хвосте он равен null. Для следующих стадий используйте
final_rank. Не используйте наличие записи в scores.parquet как признак.

Кеш v2 разделяет модель из Hub, локальные снимки и тестовые скореры.
Локальный снимок проверяется при score, включая попадание в кеш.
Подставной скорер должен задавать строковый cache_identity и менять его
при изменении своей логики. Старые кеши сохраняются, первый score с v2
заново выполнит инференс. Для старых запусков сохранена проверка полных
хешей metadata.json. В формате 2 изменение только таймингов при повторной
оценке 07b/08 не мешает повторной оценке 09.

Выберите all или три отдельные стадии со свободным run_id.
Повторная оценка сохранённых результатов обходится без модели, сети и Torch.

```powershell
python -m main --config configs/wands_rerank.yaml                # all
python -m main --config configs/wands_rerank.yaml --stage score
python -m main --config configs/wands_rerank.yaml --stage rerank
python -m main --config configs/wands_rerank.yaml --stage evaluate
```

`score` проверяет режим, `split_id`, контрольные суммы запросов, каталога,
выбранных выдач 08 и BM25 `judged_pool`, затем считает логиты для всех пар
головы до максимальной глубины (полный `full_catalog` top-N и голова BM25
`judged_pool` до 50) один раз на пару `(request_id, item_id)`. Сырые логиты
сохраняются в `scores.parquet`; кеш `ce_<key>.parquet/.json` разделён по обоим
текстам, модели, ревизии, параметрам токенизации/вычислений и проверяет SHA-256
Parquet и полезной нагрузки. При попадании в кеш модель не загружается.
`rerank` для каждого `N` из `depths` заново сортирует первые `min(N, L)` по
убыванию логита, затем исходному рангу и `item_id`, хвост оставляет на месте;
сохраняются `source_rank`, `source_score`, `ce_logit`, `final_rank`,
`was_reranked`, контрольные списки и проверяются состав/голова/хвост/ранги.
`evaluate` считает `full_catalog` (Recall@10, MRR@10, Judged@10, Recall@100,
Judged@100, пустые выдачи и потолок Recall@10 внутри исходного top-N) и
отдельный `judged_pool` NDCG@10 по всем размеченным парам BM25 из 07b с
проверкой совпадения ключей с judgments. Парные интервалы — 10 000 повторов,
seed 42, общие запросы; для `rrf:N=50` дополнительно сохранены интервалы
против `dense:N=50` и `dense:N=20`.

Выходы: `outputs/wands/rerank/{full,debug}/{run_id}/` — `config.yaml`,
`metadata.json` (хеши входов 08, версии, устройство, токенизация, кеш,
тайминги, пиковая RAM/VRAM), `scores.parquet`, таблицы
`baseline_*_{split}.parquet` / `reranked_*_{split}.parquet`,
`full_catalog_{summary,bootstrap,table,per_request}.*` и при включённом
07b — `judged_pool_{summary,bootstrap,table,per_request}.*`. Занятый `run_id`
отклоняется до загрузки модели; `score → rerank → evaluate` и повторный
`evaluate` не меняют прежние входы, а подмена логитов/выдач/входов 08
отклоняется по контрольным суммам. Для выбора на train и подтверждения на
validation используйте отдельные `splits` (например `[train]`, затем
`[validation]` с выбранным источником) и фиксируйте правило выбора до
обращения к validation.

## Политики выдачи и разнообразие (10): 10a ограничения и 10b эксперимент

`src/policies/policy.py` содержит независимую проверку допустимости
(`check_admissibility`) и сборку списка с добором. Жёсткие ограничения
отключены по умолчанию: доступность товара на момент запроса
(`availability`, при `on_missing: exclude` отсутствующий статус даёт причину
`unknown_status`, при `error` — явную ошибку), запрет пары
`(request_id, item_id)`, исключение исходного товара (`source_item`) и история
`viewed`/`purchased` с режимами `allow`/`exclude`/`cooldown` по `user_id`,
`event_type`, `item_id`, `ts` и `as_of` (учитываются только `ts < as_of`;
cooldown блокирует при возрасте строго меньше окна, на границе разрешает).
При нескольких ограничениях действует любое запрещающее. `live_rank`
проверяет пары до дорогого callback-скорера (запрещённые пары ему не
передаются, голова пополняется следующими допустимыми), затем повторно
проверяет результат с учётом изменившейся доступности и добирает только из
резерва того же запроса в исходном порядке. При исчерпании возвращается
короткая выдача с явным недобором. В списках со столбцом `request_id`
все строки должны принадлежать этому запросу. Для истории с числовыми
метками времени используйте одну единицу для ts, as_of и окна. Для datetime
окно измеряется в секундах, наивные даты считаются UTC. Передавайте
`HistoryIndex` для многократного использования. При явном `final_context`
передайте полный контекст финальной проверки. Для отсутствующей истории
известного пользователя передайте пустой индекс.
В профиле WANDS нет контекста для жёстких запретов. Активные запреты
отклоняются до чтения файлов. В живом вызове их можно использовать с данными
запроса. При смене доступности квоты учитывают оставшиеся в голове товары.
Для добора из хвоста сохраняется исходный порядок.

`configs/wands_policies.yaml` применяет изолированные политики к сохранённым
спискам full_catalog этапа 09 (`bm25` без CE и `dense_ce20`): контроль,
`title_cap` (до 1 совпадающего нормализованного непустого title),
`class_cap` (до 3 одного известного `product_class`) и `mmr` (lambda=0.5,
relevance из исходной позиции головы, similarity = clip(cosine, 0, 1)).
Значения квот задают `max_per_title` и `max_per_class`. Отчёт WANDS
рассчитан на `metrics.ks: [10]` и выдачу длиной до 10 товаров.
Нормализация — NFKC, casefold, свёртка пробелов. Пропуски класса не
объединяются в общую группу и не ограничиваются квотой. Голова — до 20
позиций, K=10; хвост до 100 хранится для добора при жёстких запретах.
Квоты мягкие: нарушители откладываются, при дефиците возвращаются в исходном
порядке, число ослаблений считается по запросам и позициям. Векторы BGE
берутся из проверенного файла 08 по item_id; матрица сходства строится
только по голове текущего запроса. `evaluate` пересчитывает отчёты из
сохранённых списков, разметки, каталога и векторов без Torch/FAISS,
генерации, повторного CE и чтения `judged_pool`/`scores.parquet`.

```powershell
# Полный прогон либо две отдельные стадии. Для нового apply нужен свободный run_id.
python -m main --config configs/wands_policies.yaml              # all
python -m main --config configs/wands_policies.yaml --stage apply
python -m main --config configs/wands_policies.yaml --stage evaluate
```

Выходы: `outputs/wands/policies/{full,debug}/{run_id}/` — `config.yaml`,
`metadata.json` (хеши входов 09/08, каталога и `product_class`, векторов,
тайминги выбора и загрузки векторов, RAM), `lists_{split}.parquet` (позиции до
и после правил, происхождение и причина), `reasons_{split}.parquet` (журнал
пропусков/отложений/добора), `metrics_{split}.{json,parquet}`,
`per_request_{split}.parquet`, `diversity_{split}.parquet`,
`bootstrap_{split}.json`, `summary.json`, `summary_table.parquet`,
`bootstrap.json`. По умолчанию профиль запускает только train; подтверждение
на validation — отдельная копия профиля с `splits: [validation]` и выбранными
политиками. Пустой профиль (все разнообразные политики и ограничения
выключены) воспроизводит исходный top-K по ID и позициям. Test закрыт.

## RetailRocket: временные срезы и первые источники (11a/11b)

Профили `configs/retailrocket_personal.yaml` (задача A, рекомендации
пользователю на дату T) и `configs/retailrocket_item.yaml` (задача C,
прогноз следующего отличного товара после просмотра) изолированы от WANDS:
в них нет `data`, `retrieval`, `metrics`, случайных долей сплита, `query_text`
или BM25. Данные — только `events.csv` RetailRocket (CC BY-NC-SA 4.0,
некоммерческий эксперимент; файл не коммитится, локально
`data/retailrocket/raw/events.csv`, 94 237 913 байт, SHA-256
`3745aa83...cfecbf9e7`; режим `pinned` проверяет хеш, `local` требует
`local_identity`). Служебные даты: train T = 2015-08-03/10/17, validation
2015-08-24, test 2015-09-07 зарезервирован и отклоняется. Дата T — 00:00 UTC;
история H = [T − 28 суток, T), каталог — товары с любым событием в H
(availability выключена), цели вне каталога остаются в judgments и в
знаменателе Recall. `transactionid` не используется; события нормализуются:
`view -> viewed`, `transaction -> purchased`, `addtocart -> addtocart`;
дубли по (user_id, ts, item_id, event_type) удаляются.

```powershell
python -m main --config configs/retailrocket_personal.yaml              # all
python -m main --config configs/retailrocket_personal.yaml --stage prepare
python -m main --config configs/retailrocket_personal.yaml --stage retrieve
python -m main --config configs/retailrocket_personal.yaml --stage evaluate
python -m main --config configs/retailrocket_personal.yaml --stage sample
```

Для другой даты/режима создайте копию профиля с новым `run_id`, датой
`cutoff_utc` и `split` (temp YAML вне репозитория); для debug
`general.debug: true` берёт стабильные 10% целых запросов по
SHA-256(seed:request_id), не обрезая H/каталог/соседей. Выходы:
`outputs/retailrocket/{personal|item}/{full|debug}/{run_id}/` —
`requests.parquet`, `catalog.parquet`, `history_events.parquet`,
`judgments.parquet`, `diagnostics.json`, `candidates.parquet` (source,
source_score, source_rank, final_rank, origin, backfilled, protocol),
`metrics.json`, `per_request.parquet`, `summary.json`, `training_pairs.parquet`,
`sample_stats.parquet`, `sample_diagnostics.json`, `metadata.json` (хеши,
окна, версии, время, RAM). `retrieve` читает только requests/catalog/H и не
читает judgments; `evaluate` работает по сохранённым спискам и метрикам
`src/metrics.py` (Recall@10/100, MRR@10, min_label=1, score=−final_rank),
агрегируя объединённый per_request по чанкам. `sample` разрешён только для
train: все найденные позитивы из `recent_then_pop`/`coview_then_pop` плюс до 20
случайных без возвращения и до 20 первых по рангу слабых негативов;
пропущенные позитивы в выдачу не добавляются.

Задача A: один запрос на пользователя с событием в [T−7d, T), цели в
[T, T+7d) с максимальной меткой view=1/addtocart=2/transaction=3; источники
`pop`, `recent_then_pop`, `novel_only_pop` (новый протокол с целями и выдачей
без истории пользователя в H). Задача C: запросы по первому просмотру
пользователя в [T, T+24h) (по запросу на каждый уникальный anchor в этот
момент, `as_of=t`, `snapshot_ts=T`), цель — первый отличный просмотр строго
после t и строго до t+24h; источники `pop`, `coview_only`, `coview_then_pop`;
anchor исключается на всех путях через общий `check_admissibility`. Соседи:
направленные переходы по view в H, не более 20 предыдущих просмотров,
0 < Δt ≤ 1 800 000 мс, один голос пользователя на пару, сортировка по числу
голосов и item_id, до 100 без добора. Фиксированные окна/источники/бюджеты/
метрики сохранены в `configs/retailrocket_evaluation_manifest.json`.

Для `pinned` проверяются официальный хеш, дата и сплит. Интервал целей
train должен закончиться к началу 24 августа, а любой расчёт — к началу
7 сентября UTC. Правая граница исключается. Для C горизонт включает
и окно запросов, и время ожидания следующего просмотра. Размер выдачи
ограничен 100 товарами. Метка `is_novel` в A и C отражает отсутствие
пары пользователь–товар в истории H на момент T.

Строки двух методов выборки могут пересекаться. Для одной обучающей
таблицы вызовите `select_training_variant(pairs, method)` из
`src.retailrocket.sample` с `random_without_replacement` либо
`first_by_rank`. Общие позитивы добавляются автоматически.
Поле `n_negatives_available` показывает число кандидатов без цели
во всех группах. Слабые негативы выбираются только в группах с найденным
позитивом. Таблицы целей и статистики, отбор негативов и информация о
наличии целей не используются как признаки.

Для обновлённых полей создайте новый запуск с `prepare` или `all`.
Повторный `evaluate` читает уже сохранённые цели. Режим debug считает
диагностику по отобранным запросам, сохраняя полную историю и каталог.
Test закрыт; validation 2015-08-24 помечена как ранее использованная.

## RetailRocket: персональные рекомендации (12a/12b)

Профили `configs/personal_train.yaml` и `configs/personal_validation.yaml`
изолированы от WANDS и этапа 11: они не импортируют `implicit` при запуске
штатных профилей и переиспользуют сохранённые срезы `11-fix` через явный
список `personal.slices` с датой, сплитом и путём. Настройка окружения для
CPU-профиля (без обновления остальных зависимостей):

```powershell
python -m pip install --only-binary=:all: implicit==0.7.3
python -m pip show implicit scipy threadpoolctl
```

На Windows проверен wheel `implicit-0.7.3-cp311-cp311-win_amd64.whl` при
Python 3.11.18, NumPy 1.26.4, SciPy 1.17.1, Polars 2.2.0, CatBoost 1.2.7,
threadpoolctl 3.8.0. Для WANDS этот профиль не требуется. Стадии
`personal` можно запускать отдельно:

```powershell
python -m main --config configs/personal_train.yaml --stage all
python -m main --config configs/personal_train.yaml --stage prepare
python -m main --config configs/personal_train.yaml --stage als
python -m main --config configs/personal_train.yaml --stage retrieve
python -m main --config configs/personal_train.yaml --stage evaluate
```

Выходы: `outputs/personal/{full|debug}/{run_id}/{cutoff}_{split}/` —
`als/` (users/items, факторы, CSR, metadata с хешами, версиями, временем и
памятью), `candidates.parquet` (источники `pop`, `recent_then_pop`,
`novel_only_pop`, `als`, `hybrid`, `novel_als`; происхождение, ранги,
оценки, причина fallback), `metrics.json`, `per_request.parquet`,
`summary.json` (включая подгруппы 1–2 и 3+ товаров истории, новые/повторные
цели и парный bootstrap), `metadata.json`. ALS обучается только на
`history_events.parquet`; `als`, `retrieve` и `features` не читают
`judgments.parquet`. Гибрид: до 100 `recent`, затем до 50 новых ALS, затем
добор `pop`, всего не более 100 уникальных товаров; вытеснение `recent`
ради квоты ALS запрещено. Неизвестный пользователь или нулевая строка ALS
явно помечаются `fallback_reason` и получают `pop`. Оценки разных
источников не смешиваются: в кандидатах есть `score_type` и `origin_score`.
Повторный `evaluate` и `apply` не переобучают ALS и CatBoost. Test закрыт;
validation 2015-08-24 остаётся ранее использованной.

Для этапа 12b добавлены стадии `features`, `rank` и `apply` (при наличии
секции `personal.model`; она же включается в `all`). Схема `personal_v1`
зарегистрирована в `src/features.py` со строгим списком 11 признаков; WANDS
продолжает использовать `query_title_overlap_v1`/`v2` и прежний токенизатор.
`features.parquet` строится на всех запросах по `hybrid`-кандидатам без
чтения `judgments.parquet`. `rank` использует только более ранние train-срезы
(03.08 → 10.08; 03.08+10.08 → 17.08; 03.08+10.08+17.08 → 24.08), соединяет
бинарные метки строго по `(request_id, item_id)`, оставляет исходные степени
1–3 в judgments среза, отсекает константные группы только при обучении и сохраняет
порядок дат, пользователей и `hybrid_rank`. `apply` загружает готовые признаки,
списки и модель, пересортировывает ровно ту же сотню (score desc, более
ранний `hybrid_rank`, затем `item_id`) и сохраняет `ranked_candidates.parquet`
с `ranker_score` и исходным `hybrid_rank`. `evaluate` добавляет источник
`hybrid_ranked` и парные интервалы `hybrid_ranked_vs_hybrid`; при сортировке
тех же ID Recall@100 совпадает на каждом запросе. `features` и `apply` не
читают `judgments.parquet`, `evaluate` требует его вернуть. Зафиксированные
параметры, признаки, критерии и расписание окон лежат в
`configs/personal_manifest.json`.

При продолжении запуска personal формата 2 сверяются конфигурация, срезы и
сохранённые файлы. У каждого обучающего среза конец окна меток должен быть
не позже момента прогноза. Файл judgments проверяется по SHA-256 только перед
его чтением. Для debug сначала подготовьте срезы этапа 11 с тем же debug и
seed, затем укажите их в slice_dir. Для personal_v1 нужен источник novel_als.
Секцию model можно добавить к готовому отбору один раз. Чтобы заменить
параметры, повторить als, retrieve или rank либо продолжить старый запуск
формата 1, создайте новый run_id. Срезы 11-fix подходят без пересборки.
После промежуточных стадий выполните evaluate. Отчёт актуален только при
наличии блока evaluation в корневом metadata.json.
В sources.hybrid поля groups_nonconstant и positive_pairs описывают текущую
дату. Поле ranker.training_stats.fit_groups описывает предыдущие окна.

## Сравнение готовых цепочек (13a, benchmark B/C)

`configs/benchmark_bc.yaml` задаёт именованные цепочки и пары для train-частей
RetailRocket personal (`recent_then_pop`, `hybrid`, `hybrid_ranked`, отдельный
диагностический протокол `novel_only_pop`/`novel_als`) и WANDS (`BM25`, `BGE
dense`, `dense + CE20` из сохранённых запусков 08–09). Запуск только читает
сохранённые артефакты, не импортирует тяжёлые модели (CatBoost/implicit/torch/
transformers/faiss), не обращается к сети и не меняет входные каталоги:

```powershell
python -m main --config configs/benchmark_bc.yaml --stage compare
```

Результат публикуется только после успешной проверки входов в
`outputs/compare/{run_id}/`: `summary.csv` (одна строка на цепочку, задачу,
дату и протокол), `comparisons.json` (парные изменения, W/T/L, описательные
95%-интервалы, bootstrap 10000/seed 42, разбивка подгрупп и объяснение
появившихся/потерянных позитивов и первого попадания), компактный
`per_request.parquet`, `manifest.json` (хеши, версии, коды, тайминги, память,
ограничения) и `report.md`. Для personal требуется формат 2 с актуальным блоком
`evaluation`; для WANDS проверяются frame-checksums, стабильные хеши metadata,
ссылки 08↔09 и stale-отчёты. Пустой запрос не отбрасывается inner join; разные
denominator, потерянные ID, дубликаты, чужой бюджет, подмена файла и изменение
состава фиксированного списка (даже при совпадающем Recall@100) отклоняются до
публикации. Для ручного варианта контракт `parent_run_id` + `changed_table` +
`table_sha256` + `change_reason` проверяется по фактическому файлу; повторное
использование неизменных стадий оставлено для 13b. Стоимость общих стадий
personal и CE-скоринга не приписывается отдельным цепочкам и явно помечена как
«нет отдельного измерения».


## 13b: переиспользование стадий и Optuna ALS

Для нового personal-запуска можно указать `personal.reuse_from: путь_к_запуску_формата_2`.
Если конфигурация ALS/retrieval/features и срезы совпадают с родительским запуском
(меняется только модель или `run_id`), стадии `als`, `retrieve` и `features`
копируются с проверкой SHA-256 и не пересчитываются; новые `rank/apply/evaluate`
используют их как upstream. В metadata сохраняется блок `reuse` с `from_run_id`,
`from_metadata_sha256` и хешами файлов. При несовпадении конфигурации или подмене
любого reused-файла запуск отклоняется.

Узкий Optuna-эксперимент по ALS (13b) лежит в `configs/personal_optuna_als.yaml`
и запускается отдельной стадией:

```powershell
python -m main --config configs/personal_optuna_als.yaml --stage optuna
```

Эксперимент работает на подготовленных debug-срезах 03/10/17 августа при том же
seed и полной истории/индексе; objective — среднее `hybrid` Recall@100 по датам
10.08 и 17.08 (03.08 — справочная дата), validation 24.08 и test не используются.
Бюджет ограничен `n_trials` и `timeout_sec`; baseline ALS оценивается отдельно,
лучший trial сравнивается с baseline парным bootstrap 10000/seed 42. Результаты
публикуются в `outputs/optuna/{run_id}/`: `experiment.json`, `trials.csv`,
`report.md`, `manifest.json`; trial-артефакты — в `outputs/optuna/trials/{run_id}/`.
Нужна optional-зависимость `optuna==5.1.0` (`pip install --only-binary=:all: optuna`),
которая импортируется только в стадии `optuna`.


## Этап 14: инференс, расширенные метрики, SHAP и ошибки

- `src/personal/inference.py::PersonalInferencePack` загружает сохранённые ALS и CatBoost
  ranker (`personal_v1`), проверяет checksum/срезы и строит ranked-выдачу без fit и без
  чтения `judgments.parquet`.
- `src/personal/extended_metrics.py` добавляет `NDCG@10/100` (гейны `2^label−1` для
  label 1/2/3), `Precision@10`, `MAP@100`, `coverage`, `novelty` и `novel_item_share`.
- `src/personal/analysis.py` + `configs/personal_analysis.yaml` формируют отчёт по
  сохранённому train-запуску: расширенные метрики, парные bootstrap-интервалы,
  SHAP (`TreeExplainer`), анализ ошибок по истории/целям и проверку инференса:

```powershell
python -m main --config configs/personal_analysis.yaml --stage analyze
```

Нужна optional-зависимость `shap==0.46.0` (импортируется только в анализе). Выходы —
`outputs/analysis/{run_id}/`: `extended_metrics.json`, `comparisons.json`,
`error_analysis.json`, `shap.json`, `shap_values_sample.parquet`,
`inference_check.json`, `per_request_extended.parquet`, `report.md`, `manifest.json`.
Validation 24.08 и test не используются; профиль по умолчанию не меняется.


## Расширение 15: API инференса personal

`src/personal/api.py` поднимает FastAPI поверх `PersonalInferencePack`
(personal `hybrid + CatBoost`, ALS из зафиксированного запуска). Проверка
checksum/срезов выполняется при старте; fit и чтение `judgments.parquet` не
выполняются.

```powershell
python -m main --config configs/personal_api.yaml --stage serve
```

- `GET /health` — run_id/tag/cutoff, хеши модели/ALS/ranker, схема `personal_v1`,
  `known_requests`, `test_used=false`.
- `POST /rank` — JSON `{"request_ids": ["..."]}` (до `max_requests`, без дублей и
  неизвестных ID); ответ содержит сгруппированные `items` с `item_id`,
  `final_rank`, `ranker_score`, `origin` и provenance.
- Optional-зависимости: `fastapi==0.168.4`, `uvicorn==0.58.0`, `httpx==0.29.0`
  (httpx нужен для TestClient). Ошибка входа — 400; подмена артефакта
  отклоняется при создании приложения.


## Расширение 16: Docker (CPU)

`Dockerfile` собирает два таргета на `python:3.11-slim`:
- `base` — runtime для API (`fastapi`, `uvicorn`, `catboost`, `implicit`, `scipy`,
  `numpy`, `polars`, `omegaconf`, `libgomp1`), non-root пользователь, healthcheck
  на `/health`; артефакты не вшиваются в образ, а монтируются read-only.
- `test` — дополнительно pytest/optuna/shap/mlflow/lightgbm/bm25s/faiss и
  остальные тестовые зависимости.

```powershell
docker compose build personal-api personal-api-test
docker compose up -d personal-api
# GET http://127.0.0.1:8000/health, POST /rank
docker compose run --rm --no-deps personal-api-test   # pytest в контейнере
docker compose down
```

`docker-compose.yml` монтирует `./outputs/personal`, `./outputs/retailrocket`
и `./configs` read-only в `/app`; конфиг контейнера —
`configs/personal_api_docker.yaml` (`host: 0.0.0.0`). Для контейнерных тестов
также монтируются `./data` и `./reports` read-only (нужны интеграционным
проверкам WANDS). `.dockerignore` исключает данные, outputs, notebooks и
локальные патчи/архивы.


## Конфиг (`config.yaml`)

- `general.seed` — целое в `[0, 2**32)` для `numpy.random.seed`;
- `general.debug` — включает отладочный режим;
- `data.adapter`, `data.task` — источник и профиль (сейчас реализована только
  пара `synthetic`/`search`; `provided`, `personal`, `item` пока не подключены);
- `data.labels` — допустимые метки и их числовые значения (для synthetic должны
  совпадать с `DEFAULT_LABELS`: `Irrelevant=0 < Partial=1 < Exact=2`);
- `data.split` — доли train/validation/test (сумма 1) и `debug_fraction` из `(0, 1]`;
- `metrics.ks` — положительные целые K;
- `metrics.min_label` — порог релевантности для Recall/MRR (Exact-порог — 2);
- `metrics.names` — имена доступных метрик;
- `metrics.protocols.judged_pool` / `full_catalog` — разрешённые метрики протоколов.

## Метрики и знаменатели

Протоколы разделены и считаются отдельно:

- **`full_catalog`** — `Recall@K`, `MRR@K`, `Judged@K` на реальной выдаче;
  неразмеченные объекты сохраняют свои позиции. `NDCG` здесь не считается.
- **`judged_pool`** — `NDCG@K` на фиксированном полностью размеченном наборе пар;
  до обрезки top-K наборы пар в прогнозах и разметке должны совпадать.

Знаменатели:

- `Recall@K` — известные положительные объекты запроса (`label >= min_label`),
  включая пары вне кандидатов. Запрос без известных позитивов исключается с
  причиной `no_known_positives` (даже при пустой выдаче с позитивами Recall = 0).
- `MRR@K` — исключения те же; если позитив есть, но в top-K не попал — 0.
- `Judged@K` — доля результатов в top-K с известной меткой (включая `label = 0`);
  пустая выдача исключается с причиной `empty_output`; дополнительно выводятся
  число пустых выдач и средняя фактическая длина.
- `NDCG@K` — gain `2^label - 1`, discount `1 / log2(rank + 1)`, IDCG по всем
  оценкам группы; группы с `IDCG = 0` исключаются с причиной `zero_idcg`.
  `NDCG` использует исходные градации независимо от `min_label`.

Агрегат — макросреднее по запросам с определённым значением; для каждой метрики
возвращаются `value`, `n_total`, `n_scored` и счётчики исключений по причинам.
Если `n_scored = 0`, `value = null` (отсутствие наблюдений не заменяется нулём).

Ручной пример (K=2, `min_label=1`): A — позитивы x=2, y=1, выдача `[u, x]`,
где u без оценки; B — позитив z=2, выдача пустая; C — известен w=0, выдача `[w]`:

| Запрос | Recall@2 | RR@2 | Judged@2 |
|---|---:|---:|---:|
| A | 1/2 | 1/2 | 1/2 |
| B | 0 | 0 | исключён |
| C | исключён | исключён | 1 |
| Среднее | 0.25 | 0.25 | 0.75 |

При `min_label=2` средний Recall@2 становится 0.5. Группа с метками `[1, 2, 0]`
при K=2 даёт NDCG ≈ 0.796708.

### Baseline-оценки

`src/baselines.py`: `constant` (постоянный score), `random` (`np.random.default_rng(seed)`)
и `existing` (готовая колонка score). Ключи сортируются перед генерацией, поэтому
перестановка строк не меняет результат. Ни один baseline не читает `label`.
Baseline не подбираются по test.

## Тесты

```powershell
python -m pytest -q
```

Проверки: валидация `config.yaml`, воспроизводимость seed, обучение
`CatBoostRanker` с группировкой на CPU и конечность прогнозов, контракты
таблиц и синтетические edge-cases, детерминизм разбиений, неизменность групп
в debug-режиме, защита истории от событий на/после `as_of`, ручные примеры
метрик, протоколы, знаменатели и воспроизводимость baseline-оценок.
Тесты не скачивают датасеты и веса моделей.


### Повтор эксперимента 07a

Для нового обучения задайте свободный `feature_experiment.run_id`. Стадия `all`
отклоняет занятый каталог. Один каталог рассчитан на одного писателя.
Стадия `rank` пересчитывает прогнозы и метрики, поэтому читает сохранённые
validation_judgments. Для прогнозов только по кандидатам без разметки:

```python
from main import load_config
from src.experiments import predict_saved_candidates

cfg = load_config("configs/wands_features.yaml")
predictions = predict_saved_candidates(cfg)  # словарь по версиям
```

Контрольные суммы комплектов моделей хранятся в корневом metadata.json.
Для старых запусков без манифеста выдаётся предупреждение. Чтобы включить
полную проверку, выполните новый запуск с другим run_id.
