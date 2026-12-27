# API инференса personal

Сервис поднимается поверх `PersonalInferencePack` (personal `hybrid + CatBoost`,
ALS из зафиксированного train-запуска). Fit и чтение `judgments.parquet` не
выполняются; checksum/срезы/схема `personal_v1` проверяются при старте.

## Запуск

```powershell
python -m main --config configs/personal_api.yaml --stage serve
```

Конфиг `configs/personal_api.yaml`:

```yaml
general:
  seed: 42
  debug: false
personal_api:
  personal_run: outputs/personal/full/p14_als_train_full_v1
  date: "2015-08-17"
  host: 127.0.0.1
  port: 8000
  max_requests: 1000
```

Для контейнера используется `configs/personal_api_docker.yaml` (`host: 0.0.0.0`,
те же пути внутри `/app`). Если артефакт или срез подменён, приложение не
стартует (исключение checksum/валидации).

## Эндпоинты

### `GET /health`

Возвращает `status`, `run_id`, `tag`, `cutoff_utc`, `feature_schema_version`,
`feature_names`, `list_size`, хеши `model_sha256`, `als_metadata_sha256`,
`ranker_metadata_sha256`, `known_requests`, `test_used=false`,
`judgments_not_read=true`.

### `POST /rank`

Тело:

```json
{"request_ids": ["personal:1439769600000:1"]}
```

Ограничения: непустой список строк, без дублей, длина каждого ID ≤ 256, не более
`max_requests`, все ID должны присутствовать в `requests.parquet` выбранного
среза. Ошибки валидации — HTTP 400.

Ответ:

```json
{
  "run_id": "p14_als_train_full_v1",
  "tag": "2015-08-17_train",
  "cutoff_utc": "2015-08-17T00:00:00Z",
  "model_sha256": "...",
  "requests": [
    {
      "request_id": "...",
      "items": [
        {"item_id": "72028", "final_rank": 1, "ranker_score": 5.129, "origin": "recent"}
      ]
    }
  ],
  "test_used": false,
  "judgments_not_read": true
}
```

Ранжирование детерминировано: score desc, более ранний `hybrid_rank`, затем
`item_id`; список ограничен 100 уникальными товарами.

## Тесты

`tests/test_personal_api.py` проверяет `/health`, `/rank`, детерминированность,
совпадение с сохранённой выдачей, ошибки 400, работу без `judgments.parquet` и
отказ при подмене ALS-факторов.

Ограничение текущей версии: API не содержит аутентификации/TLS/rate limiting и
предназначен для локального/внутреннего контура.
