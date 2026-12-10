# Deployment and operations

Three ways to run the API, from simplest to production-like. All of them need a trained model first:

```powershell
.\.venv\Scripts\python.exe -m src.train      # about 15 s; writes models/model_v2.1.json + metadata
```

## 1. Local Python

```powershell
.\.venv\Scripts\python.exe tasks.py serve     # uvicorn with auto-reload on http://localhost:8000
```

Open http://localhost:8000/docs.

## 2. Docker Compose: API + Prometheus + Grafana

```powershell
docker compose up --build -d
```

| Service | URL | Notes |
|---|---|---|
| API | http://localhost:8000/docs | Reads `.env` if present |
| Prometheus | http://localhost:9090 | Alerts at `/alerts`. Bound to localhost only |
| Dashboard | http://localhost:8501 | Score and explain transactions, review queue, monitoring. Set `ADMIN_API_KEY` to also get the Models tab. Bound to localhost: it has no login of its own |
| Grafana | http://localhost:3000 | Log in as `admin` / `GRAFANA_ADMIN_PASSWORD` (default `admin`). The "Fraud Detection API" dashboard opens as the home page |

```powershell
docker compose logs -f api        # JSON logs
docker compose down               # stop (volumes with audit log and metrics are kept)
docker compose down -v            # stop and delete the volumes
```

The image is built from the root [`Dockerfile`](../Dockerfile):
- multi-stage, `python:3.13-slim`, about 760 MB
- runs as non-root uid 10001
- the trained model is baked in, so rebuild after retraining
- [`.dockerignore`](../.dockerignore) is an allow-list: only `src/`, `requirements.txt` and native model files go into the image

Run the image on its own with:

```powershell
docker build -t fraud-detection .
docker run -p 8000:8000 -e ENABLE_AUTH=true -e API_KEY=<key> fraud-detection
```

## 3. AWS: ECS Fargate with Terraform

See [deployment/aws/terraform/README.md](../deployment/aws/terraform/README.md). In short:

```bash
deployment/aws/deploy.sh      # bash: Git Bash or WSL on Windows
```

This creates:
- a VPC, and an HTTPS load balancer that blocks `/metrics`
- an ECR repository and an ECS Fargate service with 2–6 tasks, CPU autoscaling and automatic rollback
- the API key in Secrets Manager
- CloudWatch logs, which also hold the audit log

Expect roughly $40–50/month with the defaults. The configuration passes `terraform validate`, but it has not yet been applied to a real account.

## Monitoring

### Health checks

| Probe | Use |
|---|---|
| `GET /health/` | Liveness: is the process up? Used by the Docker `HEALTHCHECK` |
| `GET /health/ready` | Readiness: 503 until a model is loaded. Used by the AWS load balancer |

### Alerts

The rules are in [`deployment/monitoring/prometheus/alert_rules.yml`](../deployment/monitoring/prometheus/alert_rules.yml). A test (`tests/unit/test_monitoring_config.py`) fails if any rule or dashboard query uses a metric the app doesn't export.

| Alert | Fires when | Severity |
|---|---|---|
| `FraudAPIDown` | Prometheus can't scrape the API for 1 min | critical |
| `FraudModelNotLoaded` | API running without a model for 5 min | critical |
| `FraudAPIHighErrorRate` | More than 5% of requests return 5xx for 5 min | critical |
| `FraudAPIHighLatency` | Prediction p95 above 500 ms for 10 min | warning |
| `FraudAPIClientsRateLimited` | More than 1 request/s gets 429 for 10 min | info |
| `FraudRateUnusuallyHigh` | More than 2% of transactions flagged over 30 min (training base rate: 0.17%) | warning |
| `FraudFeatureDrift` | Any feature PSI above 0.2 for 30 min | warning |
| `FraudScoreDrift` | Score PSI above 0.2 for 30 min | warning |

No Alertmanager is configured: alerts show in Prometheus at `/alerts`. To get notifications, add Alertmanager with an email or Slack receiver.

### Data drift

At training time, the model metadata stores 10 quantile bins for every feature (from the training split) and for the scores (from the validation split). The API compares the last `DRIFT_WINDOW_SIZE` requests with those bins using the **Population Stability Index**:

| PSI | Meaning |
|---|---|
| < 0.1 | Stable |
| 0.1 – 0.2 | Moderate shift: keep an eye on it |
| > 0.2 | Significant shift: investigate the source data, and consider retraining |

About 90% of validation scores are below 2e-5, so **score PSI mostly reflects legitimate traffic**. A shift in the fraud tail shows up in the flag-rate alert instead.

### Logs and audit trail

- **App logs** are JSON, one object per line. Every line from a request carries its `request_id`, which is also returned in the `X-Request-ID` header.
- **Audit log** (`logs/audit.jsonl`, or stdout on AWS): one line per scored transaction, with request ID, prediction ID, model version, threshold, score, decision and the input. Load it with `pandas.read_json(path, lines=True)`.

## Retraining with analyst feedback

Analysts' verdicts (`POST /api/v1/feedback`) are stored with each transaction. `python -m src.retrain` turns them into a new model version, but **only promotes it if it is at least as good as the active model**:

1. It rebuilds the active model's train / validation / test split (same seed, sizes and strategy, from its metadata), so the comparison uses test rows that neither model trained on.
2. It loads the labelled transactions. Any that are identical to a validation or test row are dropped, because training on them would leak the evaluation data. The newest 20% are held out as a "recent feedback" check.
3. It trains a candidate on the base training data plus the feedback, with the same settings as `src.train`.
4. It compares both models on the test split, and on the recent feedback when that contains both classes. The candidate is promoted only if its test PR-AUC is at least `--min-improvement` (default 0) higher and it isn't worse on recent feedback. A promoted version becomes active in the registry, and running APIs hot-reload it. A rejected one is kept for inspection and logged in the registry history.
5. It writes `reports/retrain_<version>.md`.

```powershell
docker compose run --rm retrain                 # with the Compose stack (shares the API's database)
docker compose run --rm retrain --dry-run       # compare only, change nothing
.\.venv\Scripts\python.exe -m src.retrain --min-labels 50   # without Docker
```

Fewer than `--min-labels` (default 20) usable labels means nothing is trained; that is logged as `retrain_skipped`. To retrain on a schedule, run the command from cron or Windows Task Scheduler, e.g. nightly.

**Caveat:** analysts mostly review *flagged* transactions, so the labels over-represent fraud and the model's own mistakes. The base test split remains the main yardstick for exactly that reason.

## Releasing a new model

1. Train under a new version: `python -m src.train --version v2.2`. Read `reports/training_report_v2.2.md`.
2. Compare it with the current model: `python -m src.models.registry list` shows each version's test PR-AUC, precision and recall.
3. **Activate it without a restart:** `python -m src.models.registry activate v2.2 --reason "..."`, or `POST /api/v1/admin/models/v2.2/activate` with the admin key. Every API process that shares the `models/` folder switches within `MODEL_RELOAD_INTERVAL` (30 s). With Docker Compose, `models/` is mounted from your machine, so the container sees new versions straight away.
4. **Roll back** the same way, by activating the previous version. Every change is logged in `models/registry.json`.

On AWS each task has the models baked into its image, so a new version still means rebuilding and redeploying (`deploy.sh`). The registry is for single-host and Compose setups.
