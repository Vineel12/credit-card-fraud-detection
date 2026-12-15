# Fraud Detection API

A credit-card fraud detection service: an **XGBoost** model trained on the Kaggle credit-card dataset, served by **FastAPI** with **SHAP** explanations, Prometheus metrics, drift monitoring, Docker and an AWS (ECS Fargate) Terraform setup.

On a held-out test set the model catches **78% of frauds (73 of 94) with 90% precision**: 8 false alarms among 55,039 legitimate transactions. Its probabilities are **calibrated**, so a score of 0.9 really means about a 90% chance of fraud. A single prediction takes **about 5 ms** of server time.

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
| **Model** | XGBoost on 29 features (`V1`–`V28`, `Amount`), chosen over 4 alternatives by cross-validation and tuned with Optuna. Stratified train/validation/test split, early stopping on PR-AUC, Platt-calibrated probabilities, decision threshold chosen on validation and saved with the model, native JSON model format (no pickles), optional MLflow tracking |
| **API** | `/api/v1/predict`, `/predict/batch` (up to 1000), `/explain` (SHAP top features), `/health/*`, `/metrics/`. Validates input (rejects NaN, unknown fields and negative amounts) |
| **Security** | Optional API key (`X-API-Key`, kept in a secret store on AWS), per-client rate limiting, CORS and trusted hosts from config, security headers, no error details or secrets in responses |
| **Dashboard** | Streamlit app (`docker compose up`, http://localhost:8501): score a transaction with a SHAP waterfall of *why*, a review queue where analysts confirm or correct decisions, monitoring (flag rate, drift per feature, model vs. analysts) and, with the admin key, model switching |
| **Feedback loop** | Every prediction stored (SQLite). Analysts confirm or correct decisions via the API. `python -m src.retrain` trains a candidate with those labels and promotes it only if it beats the active model on the same held-out test set. Model versions switch **without a restart** (registry + hot reload, admin API) |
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

Try it from a second terminal. This transaction has extreme values for the model's most important features, so it is flagged (`is_fraud: True`, calibrated probability about 0.93):

```powershell
$tx = @{ Time = 0; Amount = 1.0 }; 1..28 | ForEach-Object { $tx["V$_"] = 0.0 }
$tx.V14 = -9; $tx.V4 = 6; $tx.V10 = -6; $tx.V12 = -8
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/predict -ContentType "application/json" -Body ($tx | ConvertTo-Json)
```

Or run the full stack with monitoring:

```powershell
docker compose up --build -d     # API :8000, dashboard :8501, Prometheus :9090, Grafana :3000 (admin/admin)
```

## Model performance

Model `v2.3`, test split (55,133 transactions, never used for training, calibration or the threshold), threshold 0.321 (calibrated probability):

| PR-AUC | ROC-AUC | Precision | Recall | F1 | Caught / false alarms / missed |
|---|---|---|---|---|---|
| **0.824** | 0.983 | **0.901** | **0.777** | 0.834 | 73 / 8 / 21 |

With 94 test frauds, one split is a noisy estimate: recall has a 95% confidence interval of 68–85%. **Over 10 random splits, PR-AUC averaged 0.852 ± 0.030**, with precision 0.93 and recall 0.80. Repeated transactions are removed before splitting, so no test row has a twin in training ([report](reports/deduplication.md)).

How the model was chosen:

- **Model family:** XGBoost beat LightGBM, random forest, CatBoost and logistic regression in 5-fold cross-validation ([comparison](reports/model_comparison.md)).
- **Settings:** tuned with Optuna. The gain was within noise ([tuning](reports/tuning/xgb_tuning.md)).
- **Calibration:** Platt scaling ([calibration](reports/calibration_comparison.md)).

The [model card](docs/MODEL_CARD.md) has the details and limitations. It also explains why v2.1's higher score (0.879) does not mean a better model. The precision of v1.0 was 0.24 before an early-stopping bug was fixed.

## Project structure

```
├── dashboard/            Streamlit dashboard: app.py (UI), client.py (API client), charts.py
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
├── Dockerfile, compose.yaml, .dockerignore   API image and local stack
├── Dockerfile.dev        Development/experiment container (tests, training, tuning)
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

Retrain with different settings under a new version tag, for example with a business-cost threshold:

```powershell
.\.venv\Scripts\python.exe -m src.train --version v2.2 --threshold-strategy cost --cost-fn 200 --cost-fp 5
```

Model experiments need the extra libraries in `requirements-ml.txt` (LightGBM, CatBoost, Optuna, MLflow):

| Command | What it does |
|---|---|
| `python scripts/compare_models.py` | Compare 5 model families with 5-fold CV → `reports/model_comparison.md` |
| `python scripts/tune_xgboost.py` | Optuna search, then a CV check → `reports/tuning/` |
| `python scripts/compare_calibration.py` | Choose a calibration method → `reports/calibration_comparison.md` |
| `python scripts/ieee_entity_features.py` | Test velocity/aggregate features on the IEEE-CIS data (separate download from Kaggle) → `reports/ieee_entity_features.md` |
| `python scripts/compare_deduplication.py` | Measure the effect of repeated transactions over 10 splits → `reports/deduplication.md` |
| `python -m src.retrain` | Retrain with analyst feedback; promote only if better → `reports/retrain_<version>.md` |
| `python -m src.models.registry list` / `activate <version>` | See model versions; switch the served one (running APIs follow within 30 s) |
| `python -m src.train --mlflow` | Also log the run (params, metrics, model, report) to MLflow; browse with `mlflow ui` |
| `python scripts/benchmark_api.py` | Measure latency and throughput of a running API |

**If your local Python environment is blocked** (for example, Windows Smart App Control can block the compiled packages in `.venv`), run everything in the development container instead:

```powershell
docker build -f Dockerfile.dev -t fraud-dev .
docker run --rm -v "${PWD}:/work" fraud-dev python tasks.py check
docker run --rm -v "${PWD}:/work" fraud-dev python -m src.train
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
- The scores above use a random split. Trained on earlier hours and tested on later ones, the model reaches **PR-AUC 0.80 and recall 73%** instead ([time-split report](reports/time_split_evaluation.md)). That is the better estimate for future traffic.
- SHAP explanations describe the raw (uncalibrated) model score. See the model card.
- Rate limits, metrics and drift windows are kept per process. Scale with more containers, not more workers.
- The AWS Terraform passes `terraform validate` but has not been applied to a real account yet.
