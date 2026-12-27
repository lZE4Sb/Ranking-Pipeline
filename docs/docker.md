# Docker (CPU)

`Dockerfile` собирает два таргета на `python:3.11-slim`:

- `base` — runtime для API: pinned-зависимости (`numpy==1.26.4`, `polars`,
  `omegaconf`, `catboost`, `implicit`, `scipy`, `threadpoolctl`, `fastapi`,
  `uvicorn`, `httpx`), системный `libgomp1`, non-root пользователь, healthcheck
  на `/health`.
- `test` — расширяет `base` тестовыми зависимостями (`pytest`, `optuna`, `shap`,
  `mlflow`, `lightgbm`, `scikit-learn`, `bm25s`, `faiss-cpu`, `psutil`) и
  копирует `tests/` и `reports/`.

Артефакты в образ не вшиваются: `docker-compose.yml` монтирует read-only
`outputs/personal`, `outputs/retailrocket`, `configs` в `/app`.

## Команды

```powershell
docker compose build personal-api personal-api-test
docker compose up -d personal-api
docker ps --filter "name=rankingpipeline-personal-api-1"
# GET http://127.0.0.1:8000/health
docker compose run --rm --no-deps personal-api-test   # pytest в контейнере
docker compose down
```

Сервис `personal-api` использует `configs/personal_api_docker.yaml`
(`host: 0.0.0.0`, дата `2015-08-17`). Тестовый сервис дополнительно монтирует
`./data` и `./reports` read-only, чтобы интеграционные проверки WANDS не
пропускались.

## Проверки

На текущем HEAD подтверждено:

- `docker compose build personal-api personal-api-test` — успешно;
- контейнер `personal-api` — healthy, `/health` 200, `/rank` 200 × 100 товаров;
- `docker compose run --rm --no-deps personal-api-test` — **247 passed**.

`docker compose down` удаляет контейнеры и сеть; локальные `outputs/` и `data/`
остаются на хосте.
