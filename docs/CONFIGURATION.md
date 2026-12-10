# Configuration

All settings live in one typed class, [`src/utils/config.py`](../src/utils/config.py) (pydantic-settings). Each setting is read from an **environment variable of the same name in upper case**, or from a **`.env` file** in the project root. Copy [`.env.example`](../.env.example) to get started. Invalid values, such as `LOG_FORMAT=xml` or `FRAUD_THRESHOLD=1.5`, stop the app at startup with a clear error.

Priority: environment variable > `.env` > default.

## API

| Variable | Type | Default | Description |
|---|---|---|---|
| `API_HOST` | str | `0.0.0.0` | Interface for `python -m src.api.main` |
| `API_PORT` | int | `8000` | Port for `python -m src.api.main` |
| `API_WORKERS` | int | `1` | Uvicorn worker processes. Keep it at 1 in containers and scale with replicas: metrics, rate limits and drift are tracked per process |
| `API_DEBUG` | bool | `false` | Auto-reload (development only) |
| `CORS_ORIGINS` | comma-separated list | empty | Browser origins allowed to call the API, e.g. `https://app.example.com`. Empty means no cross-origin access |
| `ALLOWED_HOSTS` | comma-separated list | `*` | Accepted `Host` headers, e.g. `api.example.com`. On AWS, keep `*`: the load balancer's health checks use the task IP |

## Model

| Variable | Type | Default | Description |
|---|---|---|---|
| `MODEL_VERSION` | str | `v2.1` | Which `models/model_<version>.json` to load when there is no `models/registry.json`, and the tag `python -m src.train` saves under. Once a registry exists, its active version wins |
| `MODEL_RELOAD_INTERVAL` | int, seconds | `30` | How often each API process re-reads `models/registry.json` and switches to a newly activated version. `0` = only at startup |
| `MODEL_NAME` | str | `xgboost_fraud_detector` | Descriptive name stored in the model metadata |
| `FRAUD_THRESHOLD` | float 0–1 | unset | **Override** for the threshold saved with the model. Leave unset unless you have a reason; retraining with `--threshold-strategy cost` is the better way to change it |
| `TEST_SIZE` | float | `0.2` | Share of data held out for the final test report (training only) |
| `VAL_SIZE` | float | `0.2` | Share used for early stopping and choosing the threshold (training only). `TEST_SIZE + VAL_SIZE` must be below 1 |
| `RANDOM_STATE` | int | `42` | Seed for the data split and the model (training only) |
| `TARGET_COLUMN`, `FEATURE_COLUMNS` | — | `Class`; `Time,V1..V28,Amount` | The dataset's column layout. Not normally changed |

## Security

| Variable | Type | Default | Description |
|---|---|---|---|
| `ENABLE_AUTH` | bool | `false` | Require the `X-API-Key` header on prediction endpoints, `/health/info` and `/metrics/health-metrics` |
| `API_KEY` | secret | empty | The key. **The app refuses to start** with `ENABLE_AUTH=true` and an empty or placeholder key. It never appears in logs, `/health/info` or model files |
| `RATE_LIMIT_PER_MINUTE` | int | `100` | Requests per client per minute for `/predict` and `/explain` together. `0` disables |
| `RATE_LIMIT_BATCH_PER_MINUTE` | int | `20` | Same, for `/predict/batch` |
| `ADMIN_API_KEY` | secret | empty | Key for `/api/v1/admin/*` (header `X-Admin-Key`). Empty = admin endpoints disabled (403). Must differ from `API_KEY`; placeholders are refused at startup |
| `FORWARDED_ALLOW_IPS` | uvicorn setting | `127.0.0.1` | Proxy IPs whose `X-Forwarded-For` is trusted, so rate limiting sees real client IPs. Set by the AWS Terraform |

Generate a strong key with:

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
```

## Logging, audit and monitoring

| Variable | Type | Default | Description |
|---|---|---|---|
| `LOG_LEVEL` | `DEBUG`/`INFO`/`WARNING`/`ERROR`/`CRITICAL` | `INFO` | Root log level |
| `LOG_FORMAT` | `json` / `text` | `json` | `json` for log collectors (one object per line, with `request_id`), `text` for reading in a terminal |
| `AUDIT_LOG_ENABLED` | bool | `true` | Write one JSON line per scored transaction (request ID, prediction ID, model version, threshold, score, decision, input) |
| `AUDIT_LOG_PATH` | path | `logs/audit.jsonl` | Where the audit log goes. Use `/dev/stdout` on platforms with ephemeral disks (the AWS setup does) |
| `PREDICTION_STORE_ENABLED` | bool | `true` | Store every scored transaction and analyst feedback in SQLite (powers the review endpoints and retraining). Off on AWS by default: Fargate disks are ephemeral |
| `PREDICTION_STORE_PATH` | path | `data/predictions.db` | SQLite file. Several processes on one host can share it; for several hosts, move to a server database |
| `ENABLE_METRICS` | bool | `true` | Serve `/metrics/` for Prometheus |
| `DRIFT_WINDOW_SIZE` | int | `1000` | Recent requests used to compute drift (PSI), per process |
| `DRIFT_MIN_SAMPLES` | int | `200` | Drift is only reported once the window holds this many requests |

## Paths

| Variable | Default | Description |
|---|---|---|
| `DATA_DIR` | `<project>/data` | Training data (`data/raw/creditcard.csv`) |
| `MODELS_DIR` | `<project>/models` | Model files |
| `LOGS_DIR` | `<project>/logs` | App log and default audit log |

## Docker Compose only

| Variable | Default | Description |
|---|---|---|
| `GRAFANA_ADMIN_PASSWORD` | `admin` | Grafana admin password. Grafana asks you to change `admin` on first login |

## Examples

Production-like local run:

```dotenv
ENABLE_AUTH=true
API_KEY=<output of the command above>
LOG_FORMAT=json
CORS_ORIGINS=https://dashboard.example.com
ALLOWED_HOSTS=api.example.com
```

Development (readable logs, no auth):

```dotenv
LOG_FORMAT=text
LOG_LEVEL=DEBUG
API_DEBUG=true
```
