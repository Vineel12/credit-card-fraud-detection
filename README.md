# Fraud Detection API

A credit-card fraud detection service: an **XGBoost** model trained on the Kaggle credit-card dataset, served by **FastAPI** with **SHAP** explanations, Prometheus metrics, drift monitoring, Docker and an AWS (ECS Fargate) Terraform setup.

On a held-out test set the model catches **81% of frauds (80 of 99) with 95% precision**: 4 false alarms among 56,863 legitimate transactions. A single prediction takes **about 7 ms**.

## Contents

- [What's in it](#whats-in-it)
- [Quick start](#quick-start)
- [Model performance](#model-performance)
- [Project structure](#project-structure)
- [Development](#development)
- [Documentation](#documentation)
- [Limitations](#limitations)

## What's in it

| Area | What it does |
|---|---|
| **Model** | XGBoost on 29 features (`V1`–`V28`, `Amount`). Stratified train/validation/test split, early stopping on PR-AUC, decision threshold chosen on validation and saved with the model, native JSON model format (no pickles) |
| **API** | `/api/v1/predict`, `/predict/batch` (up to 1000), `/explain` (SHAP top features), `/health/*`, `/metrics/`. Validates input (rejects NaN, unknown fields and negative amounts) |
| **Security** | Optional API key (`X-API-Key`, kept in a secret store on AWS), per-client rate limiting, CORS and trusted hosts from config, security headers, no error details or secrets in responses |
| **Observability** | JSON logs with a request ID on every line; an audit log of every prediction; Prometheus metrics; PSI data-drift detection; 8 alert rules; a Grafana dashboard |
| **Deployment** | Multi-stage Docker image (non-root), `compose.yaml` (API + Prometheus + Grafana), Terraform for AWS ECS Fargate behind an HTTPS load balancer |
| **Quality** | 120+ tests (96% coverage) using a tiny synthetic model, so no dataset is needed; ruff and mypy; pre-commit hooks; GitHub Actions CI |

## Quick start

Requires Python 3.11+ (developed and tested on 3.13). Commands are for PowerShell on Windows. On macOS or Linux, use `.venv/bin/python`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe tasks.py install                  # dependencies + pre-commit hook
```

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `data/raw/`, then:

```powershell
.\.venv\Scripts\python.exe -m src.train                      # about 15 s; writes models/ and reports/
.\.venv\Scripts\python.exe tasks.py serve                    # http://localhost:8000/docs
```

Try it from a second terminal. This transaction has extreme values for the model's most important features, so it is flagged (`is_fraud: True`, probability about 0.995):

```powershell
$tx = @{ Time = 0; Amount = 1.0 }; 1..28 | ForEach-Object { $tx["V$_"] = 0.0 }
$tx.V14 = -9; $tx.V4 = 6; $tx.V10 = -6; $tx.V12 = -8
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/predict -ContentType "application/json" -Body ($tx | ConvertTo-Json)
```

Or run the full stack with monitoring:

```powershell
docker compose up --build -d     # API :8000, Prometheus :9090, Grafana :3000 (admin/admin)
```

## Model performance

Model `v2.0`, test split (56,962 transactions, never used for training or tuning), threshold 0.774:

| PR-AUC | ROC-AUC | Precision | Recall | F1 | Caught / false alarms / missed |
|---|---|---|---|---|---|
| **0.881** | 0.975 | **0.952** | **0.808** | 0.874 | 80 / 4 / 19 |

With 99 test frauds, recall has a 95% confidence interval of 72–87%. The [model card](docs/MODEL_CARD.md) has the details, limitations and how this compares with v1.0: precision rose from 0.24 to 0.95, after an early-stopping bug was found and fixed.

## Project structure

```
├── src/
│   ├── api/              FastAPI app: main.py, routes/, middleware/, schemas, auth + rate limiting, audit log
│   ├── models/           FraudDetector (train/predict/explain/save/load), evaluation metrics, features
│   ├── monitoring/       PSI drift detection
│   ├── utils/            Settings (pydantic-settings), JSON logging
│   └── train.py          Training CLI: python -m src.train --help
├── tests/                unit/ and api/ tests (pytest)
├── scripts/              eda.py (charts), experiment_training_setup.py
├── reports/              Training reports and experiment results
├── docs/                 API, configuration, deployment, model card, EDA, presentation
├── deployment/
│   ├── monitoring/       Prometheus config + alert rules, Grafana dashboard
│   └── aws/              Terraform (ECS Fargate) and deploy.sh
├── Dockerfile, compose.yaml, .dockerignore
├── pyproject.toml        pytest, coverage, ruff, mypy settings
├── tasks.py              Task runner: install, train, serve, test, lint, check, docker
└── IMPROVEMENT_PLAN.md   The step-by-step plan this version was built from, with results per phase
```

Not in git: `data/` (dataset), `models/` (regenerate with `python -m src.train`), `logs/`, `.env`.

## Development

```powershell
.\.venv\Scripts\python.exe tasks.py check      # lint + format check + mypy + tests (what CI runs)
.\.venv\Scripts\python.exe tasks.py test       # tests with coverage
.\.venv\Scripts\python.exe tasks.py format     # auto-fix lint + format
```

Retrain with different settings, for example a business-cost threshold:

```powershell
.\.venv\Scripts\python.exe -m src.train --version v2.1 --threshold-strategy cost --cost-fn 200 --cost-fp 5
```

## Documentation

| Document | Contents |
|---|---|
| [docs/API.md](docs/API.md) | Endpoints, request and response examples, errors, headers, metrics |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Every setting and environment variable |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Local, Docker Compose and AWS; alerts; drift; releasing a model |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | Data, training, performance, limitations, intended use |
| [docs/eda/](docs/eda/README.md) | Exploratory charts (`python scripts/eda.py`) |
| [docs/BEGINNERS_GUIDE.md](docs/BEGINNERS_GUIDE.md) | The concepts behind the project, explained from scratch |
| [docs/presentation/](docs/presentation/) | Presentation outlines |
| [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) | Review findings and what changed in each phase |

## Limitations

- `V1`–`V28` are anonymised PCA features that exist only in this dataset. A real deployment needs the original features and a retrained model.
- The data covers 2 days, and the split is random rather than by time, so the scores above are likely optimistic for future traffic.
- Probabilities are not calibrated: use `is_fraud`, or compare the score with the threshold.
- Rate limits, metrics and drift windows are kept per process. Scale with more containers, not more workers.
- The AWS Terraform passes `terraform validate` but has not been applied to a real account yet.
