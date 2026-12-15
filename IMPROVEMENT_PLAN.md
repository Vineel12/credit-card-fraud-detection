# Fraud Detection V2 — Review & Step-by-Step Improvement Plan

> Created 2026-12-01 after reading every file in the project (except the `.venv` and the 150 MB `creditcard.csv`).
> Work through the phases **in order**. Tick a box `[x]` when an item is done.
> The existing `README.md` was left as it is. It gets rewritten in Phase 6.

---

## 1. What the project was at review time (before Phase 0)

| Area | Files | State |
|------|-------|-------|
| **Model** | `src/models/fraud_detector.py` | XGBoost with a StandardScaler, plus a SHAP TreeExplainer. Trained on the Kaggle credit-card dataset (284,807 rows, 30 features). |
| **API** | `src/api/main.py`, `routes/*.py`, `middleware/*.py` | FastAPI with `/api/v1/predict`, `/predict/batch`, `/explain`, `/health/*` and `/metrics/*` |
| **Config** | `src/utils/config.py`, `.env.example` | Hand-written class that reads environment variables. The `.env` file is never actually loaded. |
| **Scripts** | `train_model_script.py`, `tune_threshold.py`, `stress_test_model.py`, `debug_import.py` | One-off scripts run from the project root |
| **Saved model** | `models/*_v1.0.joblib`, `metadata_v1.0.json` | Test-set metrics at threshold 0.5: AUC 0.982, precision 0.235, recall 0.857 |
| **Tests** | `tests/` | 5 tests. All 5 pass in the new venv, but 1.1 still needs fixing. |
| **Deployment** | `deployment/docker/*`, `deployment/aws/*`, `prometheus/` | Mostly scaffolding that would not run as written (details in Phase 5) |
| **Docs** | `README.md`, `docs/*.md`, 5 more top-level `.md` files | About 100 KB of docs. Several describe features that don't exist. |
| **Leftovers** | `*_output.txt`, `*_results.txt`, `tests_result.txt`, `debug_*`, `.pytest_cache` | Saved console output (UTF-16), not needed |
| **Environment** | `.venv` (Python 3.13) | Dependencies installed (Phase 0) |
| **Version control** | git, `main` branch | Created in Phase 0 |

---

## Phase 0 — Housekeeping: make it run cleanly (do this first)

- [x] **0.1 Initialise git** and make a first commit of the project as it is now, so every later change can be reviewed and undone.
- [x] **0.2 Fix `.gitignore`.** It ignores `.dockerignore` (wrong), and it doesn't cover `.venv/` or the root `creditcard.csv`. Also add `.pytest_cache/` and `*.txt` outputs.
- [x] **0.3 Move `creditcard.csv` to `data/raw/`** and update the three scripts that use the hard-coded `Path("creditcard.csv")`.
- [x] **0.4 Delete the leftovers:** `debug_import.py`, `debug_output.txt`, `metrics_output.txt`, `simulation_results.txt`, `tuning_results.txt`, `tests_result.txt`, `test_output.txt`, `.pytest_cache/`, and the empty `logs/fraud_detection.log`.
- [x] **0.5 Fix `requirements.txt` for Python 3.13.** The current pins (`numpy==1.25.2`, `pandas==2.1.4`, `scikit-learn==1.3.2`, `shap==0.43.0`) have no 3.13 wheels.
  - Split it into `requirements.txt` (runtime) and `requirements-dev.txt` (pytest, ruff, mypy, httpx).
  - Remove the unused `boto3`, `psycopg2-binary`, `redis`, `aiofiles` and `python-multipart`, and add them back only when a feature needs them.
  - Better still, move to a `pyproject.toml`.
- [x] **0.6 Install into the `.venv`** and confirm that `import shap` works. The old error came from a broken global `torch`; the venv isolates the project from it.
- [x] **0.7 Run the tests and the training script** to get a baseline.

### Phase 0 results (done 2026-12-01)

- Git repo created on `main`. Commit `c8e8a09` is the baseline, so anything deleted can be restored from it. (Its ID was `4fd589c` before the 2026-12-10 history clean-up, which also removed the original `*_output.txt` files from it; the untouched original is in the local backup bundle.)
- `.gitignore` rewritten. `.gitattributes` added so `.sh` files and the Dockerfile keep LF line endings.
- The dataset is now at `data/raw/creditcard.csv`, and the scripts read it via `config.data_dir`.
- `requirements.txt` (runtime) and `requirements-dev.txt` (+pytest, httpx) use minimum versions. `requirements.lock.txt` holds the exact versions verified on Python 3.13.12 (numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, xgboost 3.4.1, shap 0.54.1, fastapi 0.165.0, pydantic 2.14.4).
- `shap` imports cleanly in the `.venv`, so the old `torch` DLL error is gone.
- **Tests: 5 passed.** `test_metrics_endpoint` now passes only because the real model in `models/` loads at startup. The override bug in 1.1 is still there, so the fix is still needed.
- **Baseline retrain** (`MODEL_VERSION=v1.0-rerun`, 5.6 s), measured on the test set at threshold 0.5: AUC 0.976, precision 0.280, recall 0.857, F1 0.422. **`best_iteration` = 10** and probabilities only range from 0.12 to 0.84, which confirms 2.3.
- The old `v1.0` artifacts were pickled with xgboost 2.0 and sklearn 1.3, and the new versions warn when loading them. Retrain them as part of Phase 2 instead of relying on them.

## Phase 1 — Critical bugs (things that are broken right now)

- [x] **1.1 Failing test: the dependency override never applies.** `tests/conftest.py:431` overrides `src.api.main.get_fraud_detector`, but the routes depend on `src.api.dependencies.get_fraud_detector`, which is a different function, so the override has no effect and the endpoint returns 503. Fix: override the function in `dependencies`, and delete the duplicate wrappers in `src/api/main.py:111-120`.
- [x] **1.2 Authentication can never turn on.** `main.py:91` adds `SecurityMiddleware` without passing `api_key` or `enable_auth`, so `ENABLE_AUTH=true` does nothing. A second problem: raising `HTTPException` inside a `BaseHTTPMiddleware` (`security.py:58,63`) produces a 500, not a 401. Fix: return a `JSONResponse(401)` instead, or better, use a FastAPI `Security` dependency (`APIKeyHeader`).
- [x] **1.3 `/metrics/health-metrics` crashes.** `metrics.py:109-110` reads private prometheus fields (`prediction_counter._value`) on a *labelled* metric, which raises `AttributeError`. Fix: keep plain counters, or iterate `collect()`.
- [x] **1.4 Health checks block the server.** `psutil.cpu_percent(interval=1)` inside `async def` (`health.py:47`, `metrics.py:85`) freezes the whole event loop for 1 second on every call. Use `interval=None` or a sync `def`.
- [x] **1.5 Secrets get saved into model metadata.** `save_model` writes `config.to_dict()` (`fraud_detector.py:189`), so `models/metadata_v1.0.json` now contains `api_key`, `db_password`, the database URL and absolute local paths. Save only the model-relevant settings, then retrain or edit the file to remove them.
- [x] **1.6 Internal errors are returned to clients.** The global handler (`main.py:105`) and every route (`prediction.py:153,219,290`) send `str(e)` back in the response. Log the details and return a generic message with the request ID.
- [x] **1.7 Docker image won't start.** `Dockerfile` CMD runs `main:app`; it should be `src.api.main:app`. Its 4 workers each load the model and SHAP; start with 1–2.
- [x] **1.8 The threshold is set in three places, with three values.** The code defaults to 0.80 (`config.py:75`), `.env.example` says 0.5, and the saved metadata says 0.5. Keep one source of truth, stored **with the model** (see 2.5).

### Phase 1 results (done 2026-12-01)

- **1.1** The tests now override the dependencies the routes actually use (`src.api.dependencies.*`), and the duplicate wrappers in `main.py` are gone.
- **1.2** Auth is now a FastAPI dependency, `require_api_key`, using the `X-API-Key` header and a constant-time compare. It applies to all `/api/v1/*` routes plus `/health/info` and `/metrics/health-metrics`. Probes (`/health/`, `/live`, `/ready`) and the Prometheus scrape (`/metrics/`) stay public. The API refuses to start if `ENABLE_AUTH=true` and `API_KEY` is empty or still the placeholder. `SecurityMiddleware` now only adds headers. Its strict CSP is skipped for the HTML docs pages, because the old CSP blocked Swagger's CDN assets.
- **1.3** `/metrics/health-metrics` now sums the samples from `collect()` instead of reading private fields.
- **1.4** Changed to `psutil.cpu_percent(interval=None)`, which doesn't block.
- **1.5** The metadata now stores only `training_config` (model name/version, features, target, split, seed). The existing `metadata_v1.0*.json` files were cleaned to match.
- **1.6** The global handler returns `{"detail": "Internal server error", "request_id": ...}`, and the routes return generic 500 messages. Details go to the logs only.
- **1.7** Dockerfile: `src.api.main:app`, 2 workers, `python:3.13-slim`, healthcheck on `/health/`. *The image has not been built yet; that's Phase 5, which also adds the `.dockerignore` it needs.*
- **1.8** The threshold is chosen in this order: the `FRAUD_THRESHOLD` env override, then `fraud_threshold` in the model metadata, then the legacy `config.fraud_threshold`, then 0.5. The code default of 0.80 is gone. `metadata_v1.0.json` was given `fraud_threshold: 0.8`, so the API behaves as before. `v1.0-rerun` uses 0.5.
- **Found and fixed along the way:** the old `v1.0` SHAP explainer pickle can't be loaded by shap 0.54 (it needs `numba`). Because of this, **the API had been starting with no model loaded since the Phase 0 upgrade**. `load_model` now rebuilds a `TreeExplainer` from the model when unpickling fails.
- **Tests: 30 passed** (up from 5). They train a tiny model on synthetic data, so they don't need the CSV. They cover auth, threshold resolution, metadata contents, error masking, health-metrics and the explainer fallback. A smoke test with the real `v1.0` model also passed: predict, explain, docs and health-metrics all return 200, and startup is refused with a placeholder key.

## Phase 2 — ML pipeline correctness and model quality

- [x] **2.1 Data leakage: the test set picks the model.** `train()` uses the test set as the early-stopping `eval_set` (`fraud_detector.py:92`), and `tune_threshold.py` chooses the threshold on that same test set. The reported metrics are therefore optimistic. Fix: split into **train / validation / test** (e.g. 60/20/20, stratified). Use validation for early stopping and the threshold; touch test only once, for the final report.
- [x] **2.2 Scaler leakage and side effects.** `prepare_features` fits the scaler on the *full* dataset before the split. It also silently fits a new scaler at prediction time if none is loaded, and overwrites `feature_names` on every call. XGBoost doesn't need scaling at all, so the simplest fix is to drop the scaler. Otherwise, fit it on train only and wrap everything in an sklearn `Pipeline`.
- [x] **2.3 Look into the odd probability range.** The tuning output shows **0 predictions at ≥0.85**, and the simulation shows normal transactions sitting at about 0.20 and fraud at about 0.80. Probabilities this narrow and saturated suggest early stopping cut the model off after very few trees, combined with `scale_pos_weight≈578`. Check `best_iteration`, try `eval_metric="aucpr"`, give early stopping more patience, and compare with/without `scale_pos_weight`.
- [x] **2.4 Use metrics that suit imbalanced data.** Accuracy (99.5%) means nothing at 0.17% fraud. Report **PR-AUC (average precision)**, recall at a fixed precision, the confusion matrix, and a cost-based metric (cost of a missed fraud vs. a false alarm).
- [x] **2.5 Save the threshold with the model.** Pick it on validation, either by maximum F1 or by business cost, and store it in the metadata. The API should then use the model's own threshold.
- [x] **2.6 Fix or drop the `Time` feature.** It means "seconds since the first transaction in the dataset", which has no meaning for a live transaction. Either drop it or turn it into `hour_of_day`. Also add `log(Amount)`.
- [x] **2.7 Compare against baselines.** Try logistic regression, random forest, LightGBM and CatBoost with stratified K-fold cross-validation, and log the results in a table.
- [x] **2.8 Tune hyperparameters** with Optuna on the validation PR-AUC.
- [x] **2.9 Calibrate probabilities** (isotonic or Platt), so that "fraud_probability = 0.7" really means about 70%.
- [x] **2.10 Save the model safely.** Use XGBoost's own `save_model("model.json")` instead of pickle (loading a pickle can run arbitrary code). Rebuild the SHAP explainer at load time instead of pickling it.
- [x] **2.11 Add a single training CLI** (`python -m src.train --data ... --version v1.1`) that replaces `train_model_script.py` and `tune_threshold.py`, writes versioned artifacts and a metrics report, and can be repeated with the same result (fixed seeds).
- [x] **2.12 Optional: experiment tracking** with MLflow, to log parameters, metrics and artifacts for each run.

### Phase 2 results, part 1 (done 2026-12-01): 2.1–2.6, 2.10, 2.11

- **Experiment first** (`scripts/experiment_training_setup.py`, results in [reports/phase2_experiment.md](reports/phase2_experiment.md), validation split only). The old early-stopping setup was the main problem: with the same data and features, PR-AUC was **0.688 with the old setup vs 0.830 with the new one**.
- **2.1** Stratified 60/20/20 train/validation/test split (`VAL_SIZE`, `TEST_SIZE`). Early stopping and the threshold use validation. Test is used once, for the report.
- **2.2** The scaler is gone for new models (XGBoost doesn't need it). `prepare_features` never fits anything and doesn't change `feature_names`.
- **2.3** Root cause confirmed: `eval_metric="auc"` with patience 10 stopped at about 10–30 trees. Now: `aucpr`, learning rate 0.05, patience 100, giving best_iteration 705. `scale_pos_weight` = sqrt(class ratio) ≈ 24. Probabilities now cover the full 0–1 range.
- **2.4** New `src/models/evaluation.py` reports PR-AUC, ROC-AUC, precision/recall/F1, recall at precision ≥ 0.9, the confusion matrix and a cost metric for both validation and test.
- **2.5** The threshold is chosen on validation, by maximum F1 (default) or minimum cost (`--threshold-strategy cost --cost-fn --cost-fp`), and saved in the metadata.
- **2.6** `Time` is dropped. Keeping it, or adding `hour_of_day`, changed PR-AUC by less than 0.01, which is noise. `log(Amount)` was not added, because tree models are unaffected by monotonic transforms. The API still accepts `Time` but ignores it.
- **2.10** Models are saved as XGBoost JSON (`model_<v>.json`). No pickles. The SHAP explainer is rebuilt from the model at load time. Legacy `v1.0` joblib models still load, with a warning.
- **2.11** `python -m src.train` replaces `train_model_script.py` and `tune_threshold.py` (both deleted). It has a fixed seed, versioned artifacts, and writes `reports/training_report_<v>.md`.
- **New default model `v2.0`** ([report](reports/training_report_v2.0.md)), on the untouched test split: **PR-AUC 0.881, ROC-AUC 0.975, precision 0.952, recall 0.808, F1 0.874** at threshold 0.774, with 80 frauds caught, 4 false alarms and 19 missed. For comparison, v1.0 reported precision 0.235 and recall 0.857 at 0.5, and around 0.82 / 0.74 at its tuned 0.80 threshold, which was measured with leakage.
- `/explain` now returns the feature values from the model's own feature list, so it works for any feature set.
- **Tests: 39 passed.** New tests cover the split, metrics, threshold strategies, native round-trip with identical predictions, explanation values, legacy v1.0 loading and a missing model.
- Note: `stress_test_model.py` samples from the full dataset, including training rows, so its "100%" is a demo, not an evaluation.

### Phase 2 results, part 2 (done 2026-12-01): 2.7–2.9, 2.12 → model v2.1

- **Environment note:** partway through, Windows **Smart App Control** (state: on/enforce) started blocking compiled packages in `.venv`: pandas' `hashtable`, mypy's `fscache` and others, all unchanged files that had loaded earlier (Code Integrity events 3033/3077). It is a machine security setting, so it was left as is. The work continued in a new **development container**, `Dockerfile.dev` (Python 3.13 with requirements-ml), with the project mounted at `/work`. The README documents this route.
- **2.7 Model comparison** ([report](reports/model_comparison.md), `scripts/compare_models.py`), 5-fold CV on train + validation with the test split unused. XGBoost **0.855** PR-AUC beat LightGBM 0.850, random forest 0.844, CatBoost 0.822 and logistic regression 0.737, and won every fold except one against random forest.
  - LightGBM first scored 0.64, and then 0.51. Two causes: early stopping fired on log loss as well as PR-AUC (stopping after 1 tree), and its default settings with class weighting collapsed (validation PR-AUC 0.13). Both were fixed for a fair comparison. The report documents this.
- **2.8 Tuning** ([report](reports/tuning/xgb_tuning.md), `scripts/tune_xgboost.py`): 40 Optuna trials on validation (0.8325 → 0.8353), then a 5-fold CV check the search never saw: **+0.0012, better in 4 of 5 folds**. That meets the adoption rule set before running it, but the gain is **within noise**. The main finding is that the v2.0 settings were already near-optimal. The tuned values are now the code defaults (`DEFAULT_XGB_PARAMS`, `--scale-pos-weight tuned`), so a plain `python -m src.train` reproduces v2.1 exactly (verified: identical report).
- **2.9 Calibration** (`src/models/calibration.py`, [report](reports/calibration_comparison.md)): Platt scaling and isotonic regression are fitted on validation and stored as JSON in the metadata. Chosen by halving validation 10 times: **Platt** (held-out log loss 0.00294, against 0.00353 raw; isotonic was worse than raw at 0.00429). Platt is now the default `--calibration`. Ranking and PR-AUC are unchanged; the threshold is chosen on calibrated probabilities.
- **2.12 MLflow:** `python -m src.train --mlflow` logs parameters, validation and test metrics, and the model, metadata and report as artifacts. Verified with a real run (22 params, `test_pr_auc` 0.8789, 3 artifacts) plus a test using a temporary SQLite store. `mlruns/` and `mlflow.db` are gitignored. The optional libraries are in `requirements-ml.txt`.
- **Model v2.1 is the new default** (`MODEL_VERSION=v2.1`; v2.0 is still loadable). Test split, viewed once after every choice above was fixed:

  | | v2.0 | **v2.1** |
  |---|---|---|
  | PR-AUC | 0.881 | 0.879 (same within noise) |
  | Precision / recall | 0.952 / 0.808 | 0.902 / 0.838 |
  | Caught / false alarms / missed | 80 / 4 / 19 | 83 / 9 / 16 |
  | Calibrated probabilities | no | **yes**: the 50–100% band predicts 95.5% and observes 95.3% |

- **Found and documented:** SHAP explains the *raw* score, and the served probability is `platt(raw)`; both relationships were checked numerically. The explainer's `expected_value` (+2.62) is not the average prediction (about -12.5 log-odds), because tree statistics are skewed by the fraud weighting. Contributions are exact, but the baseline shouldn't be read as "a typical transaction". A follow-up would be an explainer built on background data.
- **Docs updated for v2.1:** model card (rewritten: how the model was chosen, v2.0 vs v2.1, calibration table), README, API examples recaptured from the v2.1 container, beginners guide, EDA SHAP chart, presentations, configuration, Terraform default.
- New `scripts/benchmark_api.py`: server time is unchanged at about 4.6 ms per prediction.
- **Tests: 137 passed** in the dev container (calibration, tuned `scale_pos_weight`, `--params`/`--calibration`/`--mlflow` CLI). Ruff and mypy are clean.

## Phase 3 — API and code quality

- [x] **3.1 Move to Pydantic v2.** Replace `@validator` with `@field_validator` and `.dict()` with `.model_dump()`, fix the `model_version` protected-namespace warning, and remove the redundant `Amount` validator (`ge=0` already covers it).
- [x] **3.2 Rewrite config with `pydantic-settings`.** That gives typed settings, actually loads `.env`, validates values, and puts secrets in `SecretStr`. Remove the global `config = Config()` that creates folders as soon as the module is imported (`config.py:135`). Remove unused settings (Kafka, DB, encryption) until they are needed.
- [x] **3.3 Clean up dependency injection.** Store the detector on `app.state` in the lifespan function and drop the module-level globals.
- [x] **3.4 Make predictions non-blocking.** `detector.predict` and SHAP are CPU-bound code inside `async def`. Run them with `run_in_threadpool` or make those routes plain `def`.
- [x] **3.5 Record prediction metrics.** `record_prediction` and `update_fraud_rate` exist but are never called, so `fraud_predictions_total` is always empty. Call them from the routes. Label requests by route template, not raw path, so the number of label values stays small.
- [x] **3.6 Write a real audit log.** `log_prediction` builds an entry and then discards it. Write it as JSON lines, or to SQLite/Postgres, with request ID, model version, score and decision.
- [x] **3.7 Tighten CORS and TrustedHost.** Both are `"*"`, and CORS combines `"*"` with `allow_credentials=True`. Read the allowed values from config.
- [x] **3.8 Add rate limiting** (e.g. `slowapi`). The docs promise it, but it doesn't exist.
- [x] **3.9 Use structured JSON logging** with the request ID on every line. Configure logging once; at the moment `setup_logging` and `basicConfig` in the scripts conflict.
- [x] **3.10 Read the version in one place.** `"1.0.0"` is hard-coded in `main.py`, `health.py` and `src/__init__.py`.

### Phase 3 results (done 2026-12-01)

- **3.1** Request/response models moved to `src/api/schemas.py` (Pydantic v2). Unknown fields and NaN/inf are rejected. The batch size limit uses `min_length`/`max_length`.
- **3.2** `Config` is now a `pydantic-settings` class. It reads `.env`, is typed and validated, and keeps `API_KEY` as a `SecretStr`. It no longer runs anything at import time. Unused DB/Kafka/AWS/HTTPS/encryption settings were removed. `.env.example` was rewritten to match.
- **3.3** Config, detector, audit logger and rate-limit state live on `app.state`. `create_app(config)` makes the app testable, and the module globals are gone.
- **3.4** The prediction, health and metrics routes are plain `def`, so CPU-bound inference runs in the thread pool.
- **3.5** `fraud_predictions_total{prediction_type,result}`, the prediction-duration histogram and `fraud_detection_rate` are now recorded. Request metrics are labelled by route template (unknown paths → `unmatched`). There is a new `api_request_duration_seconds` histogram.
- **3.6** The audit log (`logs/audit.jsonl`, `AUDIT_LOG_*`) writes one JSON line per scored transaction, with request ID, prediction ID, model version, threshold, score, decision and input.
- **3.7** CORS is off unless `CORS_ORIGINS` is set. Host checking is configurable with `ALLOWED_HOSTS`.
- **3.8** Rate limiting is built in: a 1-minute sliding window per API key or IP. The defaults are 100/min for predict/explain and 20/min for batch, returning 429 with `Retry-After`. Counts are kept per worker process.
- **3.9** `src/utils/logging.py` provides JSON (or text) logs with the request ID on every line, via a context variable set by `LoggingMiddleware`. A caller's `X-Request-ID` is reused if it is a safe value.
- **3.10** The version comes only from `src.__version__` (now 2.0.0).
- **Found and fixed:** sending NaN made FastAPI's 422 handler crash with a 500, because it echoes the input back. The handler now returns errors without the raw input. `/health/ready` now returns 503 when no model is loaded, so load balancers keep traffic away.
- Verified with a real `uvicorn` server on model v2.0: ready, predict (rate-limit and request-ID headers), NaN → 422, metrics labelled by route, and the audit line linked by request ID.

## Phase 4 — Tests, tooling and CI

- [x] **4.1 Unit tests:** train on a small synthetic dataset, predict, explain, save/load round-trip, threshold behaviour.
- [x] **4.2 API tests:** `/predict`, `/predict/batch` (including empty and >1000 items), `/explain`, 422 validation errors, auth on and off, every `/health/*` route.
- [x] **4.3 Test fixtures** that use a tiny trained model, so tests don't need the 150 MB CSV.
- [x] **4.4 Coverage** with `pytest-cov`; aim for 80% or more.
- [x] **4.5 Linting and formatting:** `ruff` (lint and format), `mypy`, and `pre-commit` hooks.
- [x] **4.6 CI:** a GitHub Actions workflow that runs lint, type checks, tests and a Docker build on every push.
- [x] **4.7 A task runner** (`Makefile`, `justfile` or `tasks.py`) for `install`, `train`, `test`, `serve` and `docker`.

### Phase 4 results (done 2026-12-01)

- **4.1–4.3 Tests: 90 passing, about 7 s, no CSV needed.** The fixtures train one small synthetic model per session and start the **real app** (`create_app(config)`) against it. There are no dependency mocks. The tests cover:
  - every endpoint: auth on/off, rate limits, CORS, trusted hosts, audit log, metrics labels, request IDs in logs, validation errors (NaN, unknown fields, batch limits) and masked 500s
  - the model: split, threshold strategies, round-trip, legacy v1.0
  - the training CLI, config, logging and audit failure handling
- **4.4** `pytest-cov` reports **96% coverage** (branch coverage on). CI fails below 80%.
- **4.5** `ruff` (lint and format, settings in `pyproject.toml`) and `mypy` (with the pydantic plugin) are both clean. The whole codebase was formatted once. `.pre-commit-config.yaml` runs ruff, mypy, a >1 MB file blocker (so datasets and models can't be committed) and a private-key check. All hooks passed on every file. *They aren't installed as a git hook yet. `python tasks.py install` does that.*
- **4.6** `.github/workflows/ci.yml` runs lint, format check, mypy, pytest with coverage (uploaded as an artifact), then a Docker build. *It hasn't run yet: the repo has no GitHub remote.*
- **4.7** `tasks.py` is a cross-platform task runner (`python tasks.py check | test | lint | format | typecheck | train | serve | docker | install`). I used Python instead of a Makefile so it works on Windows. `check` runs the same steps as CI.
- `requirements-dev.txt` was extended, `pyproject.toml` added (pytest, coverage, ruff, mypy config), and `requirements.lock.txt` refreshed.
- Left as is: Starlette's deprecation warning suggests the `httpx2` package instead of `httpx`. I didn't switch, because the name looks like a lookalike of a popular package and should be checked first.

## Phase 5 — Deployment and monitoring

- [x] **5.1 Add a `.dockerignore`.** Without it, `COPY . .` copies the 150 MB CSV, `.venv` and the docs into the image.
- [x] **5.2 Rebuild the Dockerfile.** Use a multi-stage build on `python:3.13-slim` (matching the dev environment), install runtime requirements only, run as a non-root user (already done), and point the healthcheck at `/health/` (the trailing slash avoids a redirect).
- [x] **5.3 Make docker-compose work.** It references files that don't exist: `Dockerfile.fraud-api`, `nginx.conf`, `prometheus.yml`, `grafana/*`, `init-scripts/`. It also hard-codes passwords, sets `DATABASE_URL` and `ENABLE_HTTPS`, which the app ignores, and uses Kafka/Zookeeper, which the app doesn't use. Fix: a slim compose (API + Prometheus + Grafana), then add other services only when they're actually used.
- [x] **5.4 Fix the Prometheus alert rules.** `fraud_detection_rules.yml` refers to metrics the app never exports (`fraud_predictions_fraud_total`, `fraud_api_response_latency_seconds_bucket`, `fraud_api_errors_total`).
- [x] **5.5 Add a Grafana dashboard JSON** covering request rate, latency p95, fraud rate and error rate.
- [x] **5.6 Fix the AWS scripts.** `setup-infrastructure.sh` creates subnets with no route table, so there's no internet access. Its security group opens port 8000 to `0.0.0.0/0`, the listener is HTTP only, and no ECS service is ever created. Better options: Terraform or AWS CDK, or a simpler target such as Render, Fly.io or Railway for a demo.
- [x] **5.7 Monitor drift.** `drift_threshold` is configured but unused. Add a PSI or KS check on incoming features and scores against the training distribution, exported as a metric.

### Phase 5 results (done 2026-12-01)

- **New layout:** `Dockerfile` and `compose.yaml` are at the repo root. Monitoring config is in `deployment/monitoring/{prometheus,grafana}`. The old `deployment/docker/` and `prometheus/` folders were removed. CI and `tasks.py` were updated to match.
- **5.1** `.dockerignore` is an allow-list: only `src/`, `requirements.txt` and native model files (`models/model_*.json`, `metadata_*.json`) are sent to the build.
- **5.2** The Dockerfile is multi-stage (`python:3.13-slim`, deps in a venv in the build stage). It runs as non-root uid 10001 with `libgomp1` for XGBoost. The healthcheck uses Python's stdlib (no curl). The model is baked into the image when present. **It runs one worker per container**: Prometheus metrics, rate limits and drift windows are kept per process, so scale by adding containers. `--proxy-headers` is on, so behind a load balancer set `FORWARDED_ALLOW_IPS`; rate limiting then sees real client IPs.
- **5.3** `compose.yaml` runs the API, Prometheus v3.4.0 and Grafana 12.0.0, with pinned versions and named volumes for the audit log and data. Prometheus and Grafana are bound to localhost only. The Grafana password comes from `GRAFANA_ADMIN_PASSWORD`. Kafka, Zookeeper, Postgres, nginx and the hard-coded passwords are gone. `docker compose config` validates.
- **5.4** The alert rules were rewritten against real metrics: API down, model not loaded, 5xx rate > 5%, p95 > 500 ms, rate limiting, flag rate > 2% (10× the training base rate), feature drift and score drift. **New test** (`tests/unit/test_monitoring_config.py`): every metric referenced by an alert or dashboard query must be exported by the running app. Run against the original rules, it flags 3 of their 4 metrics.
- **5.5** Grafana has a provisioned datasource and a "Fraud Detection API" dashboard (15 panels: overview stats, traffic, latency percentiles, flag rate, per-feature PSI with a 0.2 threshold line, the top 10 drifting features, in-flight requests and 429s). It is set as the Grafana home dashboard.
- **5.7** Drift monitoring (`src/monitoring/drift.py`): training stores 10-quantile reference bins for every feature (train split) and for scores (validation split) in the model metadata. The API keeps the last `DRIFT_WINDOW_SIZE` (1000) requests and exports `fraud_feature_psi{feature}`, `fraud_score_psi` and `fraud_drift_window_samples` once `DRIFT_MIN_SAMPLES` (200) is reached. A summary is in `/metrics/health-metrics`. Models without a reference, such as v1.0, run with drift monitoring off. v2.0 was retrained to add its reference; its metrics are identical (training is deterministic).
  - Note: 90% of validation scores are below 2e-5, so **score PSI mostly tracks legitimate traffic**. Shifts in the fraud tail are covered by the flag-rate alert.
- **Tests: 107 passed, 96% coverage.** Ruff and mypy are clean.
- **Stack verified with Docker Desktop:**
  - **Image:** builds and runs as non-root. It was 1.3 GB because XGBoost on Linux pulls in a GPU library (NVIDIA NCCL), so Linux now installs the official CPU-only `xgboost-cpu` package (platform marker in `requirements.txt`), bringing the image to **760 MB**.
  - **API container:** healthy. Batch, single predict and explain all returned 200 with 300 real transactions.
  - **Prometheus:** target up, all 8 rules loaded and healthy, none firing. Prediction, latency and drift metrics are present (score PSI about 0.08 on that oversampled-fraud sample).
  - **Grafana:** datasource OK, dashboard provisioned, all 15 panel queries run without errors. Two panels showed "No data" when there were no 5xx/429 responses; fixed with `or vector(0)`.
  - **Logs:** JSON container logs with request IDs. The audit log persists in the `api_logs` volume.
- **5.6 AWS with Terraform** (`deployment/aws/terraform/`, see its README) replaces the three broken scripts:
  - **Network:** a VPC across 2 AZs with a working internet route. Tasks run in public subnets by default, or in private subnets behind a NAT gateway with `use_nat_gateway`.
  - **Security groups:** the ALB accepts 80/443; tasks accept port 8000 **from the ALB only**.
  - **ALB:** HTTPS when `certificate_arn` is set, with HTTP redirecting to it. The health check is `/health/ready`, and `/metrics` is blocked from the internet.
  - **ECR:** immutable SHA tags, scan on push, keeps the last 20 images.
  - **ECS Fargate:** a service with circuit-breaker rollback and CPU autoscaling between 2 and 6 tasks.
  - **Secrets and IAM:** the API key is generated into Secrets Manager. IAM is least privilege: the task role has no permissions.
  - **Logs:** the audit log goes to CloudWatch (stdout), and `FORWARDED_ALLOW_IPS` makes rate limiting see real client IPs.
  - `deployment/aws/deploy.sh` creates ECR, builds and pushes the image tagged with the git SHA, then runs `terraform apply` (which asks before changing anything) and waits for the service to be stable.
  - **Validated** with the official `hashicorp/terraform:1.12.2` image: `fmt -check` is clean, `init -backend=false` installed hashicorp/aws 6.74.0 and hashicorp/random 3.9.1 (both signed), and `validate` passed. `.terraform.lock.hcl` is committed so provider versions are pinned. ⚠️ `terraform plan`/`apply` have **not** been run, because they need AWS credentials and an account.

## Phase 6 — Documentation clean-up

- [x] **6.1 Rewrite `README.md` honestly.** It currently claims: "Tests passing", "100% pass rate", encryption, auto-scaling, a `/train` endpoint, rate limiting, `test_system.py`, `tests/integration/`, `notebooks/` and Kubernetes manifests. None of these exist.
- [x] **6.2 Merge the overlapping docs.** `COMPLETE_BEGINNERS_GUIDE.md`, `DEPLOYMENT_CHECKLIST.md`, `FINAL_SYSTEM_VALIDATION.md`, `FRAUD_DETECTION_PPT_OUTLINE.md` and `PRESENTATION_FULL_CONTENT.md` overlap. Keep `README.md` and `docs/` (API, configuration, deployment, model card), and move the presentation material to `docs/presentation/`.
- [x] **6.3 Fix `docs/API.md`** so it matches the actual endpoints and response formats (OpenAPI at `/docs` is the source of truth).
- [x] **6.4 Add a model card** (`docs/MODEL_CARD.md`) covering data, metrics, threshold, limitations and intended use.
- [x] **6.5 Recreate the EDA script.** `docs/eda/*.png` exist, but the script that generated them is missing. Add `notebooks/eda.ipynb` or `scripts/eda.py`.

### Phase 6 results (done 2026-12-01)

- **6.1 README rewritten:** what exists, real metrics with confidence intervals, a quick start (its PowerShell example was run against the API, and the transaction is flagged), project structure, development commands, documentation index and limitations. The false claims are gone: `/train`, encryption, Kubernetes, "100% pass rate".
- **6.2 Consolidated docs:**
  - `FINAL_SYSTEM_VALIDATION.md` and `DEPLOYMENT_CHECKLIST.md` deleted; they were superseded status reports, and git history keeps them.
  - The presentations moved to `docs/presentation/`, each with a box of current v2.0 figures.
  - The beginners guide moved to `docs/BEGINNERS_GUIDE.md`. About 20 inaccurate passages were rewritten: "XGBoost = 100 experts voting", SHAP examples with time and location features, old auth and rate-limit code, made-up figures like "1000+ req/s" and "95%+ detection", a `/train` endpoint and a database.
  - The top level now has only `README.md` and `IMPROVEMENT_PLAN.md`.
- **6.3 Reference docs rewritten from the code:**
  - `docs/API.md` uses real responses captured from the container. Its claim that SHAP values add up to the score was checked numerically.
  - `docs/CONFIGURATION.md` covers every setting, generated from `Config`.
  - `docs/DEPLOYMENT.md` covers local, Compose and AWS, plus alerts, drift and model releases.
- **6.4 `docs/MODEL_CARD.md`:** data, training choices, test metrics with 95% intervals (recall 72–87%), the comparison with v1.0, **measured latency** (about 7 ms per prediction, about 22,000 transactions/s per container in batches), limitations and ethical considerations.
  - An earlier measurement of about 55 ms was caused by the client splitting headers and body into separate packets. Server-side timing confirmed about 4 ms.
- **6.5 `scripts/eda.py`** regenerates 4 charts: the correlation heatmap, a PCA projection with fraud drawn on top (in the old chart it was hidden), amount by class, and SHAP importance.
  - Finding: **24% of frauds are $0.90–$1.10 and 5.5% are $0** (card testing), against 5.8% and 0.6% of legitimate transactions.
- **New doc-sync tests** (`tests/unit/test_docs.py`, 16 tests) check that:
  - every API route is documented, and every documented route exists
  - every setting is documented, and every documented setting exists
  - every documented metric is exported
  - every relative link in the docs resolves

  Breaking an endpoint name or setting name in the docs in memory made them fail, as expected.
- **Tests: 123 passed, 96% coverage.** Ruff and mypy are clean. `matplotlib` was added to the dev requirements.

## Phase 7 — Optional new features (after Phases 0–6)

- [x] **7.1 Streamlit (or React) dashboard:** score a transaction, show SHAP waterfall charts, live fraud-rate charts.
- [x] **7.2 Database:** store predictions and analyst feedback (confirmed fraud / false alarm) for retraining.
- [x] **7.3 Retraining pipeline:** a scheduled job, or a protected `/admin/retrain` endpoint, that trains a new version, compares it to the current model, and promotes it only if it is better.
- [x] **7.4 Model registry and hot reload:** load a model version without restarting; A/B or shadow testing between versions.
- [ ] **7.5 Streaming:** a Kafka/Redpanda consumer that scores transactions from a topic and publishes alerts (the settings for this already exist in config).
- [x] **7.6 More realistic features:** with a dataset that has customer and merchant IDs (e.g. IEEE-CIS), add velocity and aggregate features. The PCA features here limit how much feature engineering is possible.

---

## Suggested order of work

| Step | Phases | Outcome |
|------|--------|---------|
| 1 | 0 | Clean repo, working venv, baseline numbers |
| 2 | 1 | All known bugs fixed, all tests green |
| 3 | 2.1 – 2.6, 2.10, 2.11 | Trustworthy model and metrics |
| 4 | 3 + 4 | Clean, tested API with CI |
| 5 | 2.7 – 2.9, 2.12 | Better model |
| 6 | 5 | Runnable Docker/compose stack with monitoring |
| 7 | 6 | Honest, consolidated docs |
| 8 | 7 | New features |

### Phase 7 results

Scope chosen 2026-12-10: the feedback loop (7.2, 7.4, 7.3), the dashboard (7.1) and a richer dataset (7.6). Streaming (7.5) was skipped.

**7.2 Prediction and feedback store (done 2026-12-10)**
- `src/storage/prediction_store.py` uses SQLite through Python's built-in `sqlite3`: no new dependency, and SQLAlchemy is blocked by Smart App Control here. It runs in WAL mode, is thread-safe, and stores everything in `data/predictions.db` with two tables:
  - `predictions`: every scored transaction from `/predict`, `/predict/batch` and `/explain`, with input, model version, threshold, score and decision. It is written in the background next to the audit log, so a storage error never fails a prediction.
  - `feedback`: one analyst verdict per prediction, which can be replaced.
- **New endpoints** (behind the API key):
  - `GET /api/v1/predictions`: a review queue with `flagged_only`, `unlabelled_only` and `min_probability` filters, plus paging
  - `GET /api/v1/predictions/{id}`
  - `POST /api/v1/feedback`
  - `GET /api/v1/feedback/stats`: model decisions vs. analyst verdicts as a confusion matrix, with precision and recall, per model version
- **Settings:** `PREDICTION_STORE_ENABLED` and `PREDICTION_STORE_PATH`.
  - Compose: a persistent `api_data` volume holds the database.
  - AWS: the store is **off** by default, because Fargate disks are ephemeral; it needs EFS or RDS. With the store off, the review endpoints return 503.
- **Tests:** 16 new (store: replace semantics, filters, stats, persistence across reopen, 8 concurrent writer threads; API: storage per endpoint, feedback round trip, validation, 404/503, auth). 156 pass in the dev container; mypy is clean; Terraform still validates.
- **Verified on the real stack:** predict → feedback → **container restart** → the prediction and verdict are still there, and the stats show them.

**7.4 Model registry and hot reload (done 2026-12-10)**
- **Registry:** `src/models/registry.py` keeps `models/registry.json` with the active version and a history of every change (who, when, why, previous version). It is written atomically. It also comes with a CLI: `python -m src.models.registry list | activate <version> --reason ...`.
- **Hot reload:** `src/api/model_manager.py` loads the new version **completely before swapping it in**. Requests already running finish on the old model, and a version that fails to load never replaces a working one; the registry is left untouched in that case. Each API process re-reads the registry every `MODEL_RELOAD_INTERVAL` seconds (default 30), so a change reaches every worker and container that shares `models/`. At startup the registry's active version wins over `MODEL_VERSION`.
- **Admin endpoints**, `GET /api/v1/admin/models` and `POST /api/v1/admin/models/{version}/activate`, are protected by a **separate** `ADMIN_API_KEY` (header `X-Admin-Key`). They are disabled (403) without it. The API refuses to start if that key is a placeholder or equal to `API_KEY`.
- **Compose** mounts `./models`, so versions trained or activated on the host reach the container without a rebuild. On AWS, models are baked into each image, so a new version still means a redeploy.
- **Tests:** 15 new (registry history, atomic writes, CLI, startup from the registry, admin auth, activation, a broken version that never replaces the working one, hot reload). 171 pass in the dev container; mypy is clean.
- **Verified on the real stack:** activated v2.0 **from the host CLI** and the running container switched by itself **3 seconds later** (threshold 0.193 → 0.774, no restart). Rolled back to v2.1 through the admin API. A wrong admin key gets 401, and both events are in the registry history and the JSON logs.
- Not done: shadow or A/B testing between versions.

**7.3 Retraining with safe promotion (done 2026-12-10)**
- `python -m src.retrain`:
  - rebuilds the **active model's exact split** (seed, sizes and strategy from its metadata), so the comparison uses test rows neither model trained on
  - loads analyst labels from the prediction store and **drops any identical to a validation or test row** (the leak guard)
  - holds out the newest 20% as a "recent feedback" check, then trains a candidate on base train plus feedback
  - **promotes it only if** its test PR-AUC is at least `--min-improvement` higher and it isn't worse on recent feedback; otherwise it is kept and logged as `candidate_rejected`

  It also has `--dry-run` and `--min-labels`. Below the minimum, nothing trains (`retrain_skipped`). Promotion goes through the registry, so running APIs hot-reload it.
- **Compose:** a `retrain` service (`docker compose run --rm retrain`) shares the API's database volume and writes to `./models` and `./reports`. There is also `tasks.py retrain`.
- **Tests:** 7 new (skip, promote, reject, leak guard, dry run, version naming, decision rule). 178 pass in the dev container; mypy is clean.
- **Demo on the real stack:** 250 real transactions were scored and labelled with their true class, 50 of them from the test split. The retrain service **dropped 53 as leaking** (the 50, plus 3 training rows identical to evaluation rows) and trained v2.2 on 198 labels. v2.2 scored test PR-AUC 0.8763 against v2.1's 0.8789, so it was **rejected**, correctly: the extra labels duplicated v2.1's training data, so no gain was possible. v2.1 kept serving. The demo labels and report were removed afterwards; the registry history still shows the rejection.
  - The recent-feedback check was skipped in the demo, because all labels arrived in one batch and the newest slice had no fraud.
- **Finding (data quality):** the dataset has **1,081 exact duplicate rows**. 3.8% of test rows, including 5 of the 99 test frauds, have an identical twin in training. Excluding them, v2.1's test PR-AUC is **0.872 instead of 0.879**. Model card updated. **Follow-up:** remove duplicates before splitting in `src.train`.

**7.1 Streamlit dashboard (done 2026-12-10)**
- `dashboard/` talks to the API over HTTP only, so it works against local, Compose or AWS deployments. It has four tabs:
  - **Score:** example or pasted transaction → a decision banner, the probability, and a **SHAP waterfall** (baseline → top features → "other features" → model score, in log-odds). There are buttons to record the true outcome, and CSV upload scores up to 1,000 rows with a download of the results.
  - **Review queue:** flagged, unreviewed transactions, with *Confirm fraud* / *Not fraud* and an optional note.
  - **Monitoring:** model, scored count, flag rate, scoring time, score PSI and a per-feature PSI chart (0.1 / 0.2 bands), test metrics from training, and the model vs. analyst verdicts.
  - **Models:** only with `FRAUD_ADMIN_KEY`; lists versions with metrics and history, and activates a version.
- **Packaging:** `Dockerfile.dashboard` (non-root, Streamlit health check, toolbar hidden). Compose has a `dashboard` service on `127.0.0.1:8501`, with no login of its own, hence localhost only. CI also builds the dashboard image, and there is a `tasks.py dashboard` task.
- **Tests:** 13 new.
  - The client is tested against the real app; the waterfall must add up exactly to the model's raw score.
  - Streamlit `AppTest` UI tests cover all tabs, scoring, feedback, the admin-only tab and an unreachable API.
  - 191 pass in the dev container; ruff and mypy are clean.
- **Checked by hand in the browser** against the running stack, which surfaced polish fixes:
  - truncated labels and buttons
  - Vega hiding every other feature name (V14, the biggest driver, had no label)
  - a "Saved" message that disappeared on rerun

  On real traffic, the Monitoring tab showed V1 PSI 1.55, because the demo sample came from the first hours of day 1. That is drift detection working as intended.
- **Calibration fix found along the way:** scikit-learn 1.10 deprecates `LogisticRegression(C=...)`, and 1.9 deprecates `penalty`. Platt scaling is now a direct 2-parameter maximum-likelihood fit (SciPy). On v2.1's validation data it gives the same `a`, a slightly *better* likelihood (sklearn's solver stopped early), the same test log loss to 6 decimals, and identical decisions.
- The test data written to the local prediction store during this work (308 predictions, 2 verdicts) was removed afterwards.

**7.6 Velocity and aggregate features (done 2026-12-15: no clear gain)**
- `src/models/entity_features.py`: per-entity history (counts and amounts over 1 h / 24 h / 7 d, time since the last payment, amount compared with the entity's earlier average). Every feature uses **strictly earlier** transactions only. 590,540 rows (the size of IEEE-CIS) take about 0.2 s per entity on synthetic data.
- `scripts/ieee_entity_features.py`: compares models with and without history features, with one time split and fixed XGBoost settings. It writes `reports/ieee_entity_features.md`, with a confidence interval on the gain that resamples whole cards.
- **Correction to the item above:** IEEE-CIS has no explicit customer or merchant ID. The card is approximated by card1 + addr1 + the day the card was first used; there is no merchant history.
- **Tests:** 7 new: match against a naive row-by-row version, future rows change nothing, categories learned from training rows only, and the whole experiment on synthetic files in the same layout.
- **Result** ([report](reports/ieee_entity_features.md); 590,540 transactions, trained on days 1–101, tested on days 141–183):

  | Features | Val PR-AUC | Test PR-AUC | Gain (95% CI) |
  |---|---|---|---|
  | Original columns | 0.629 | 0.510 | – |
  | + card history | 0.625 | 0.507 | -0.002 (-0.008 to +0.004) |
  | + card, card1 and email history | 0.622 | 0.509 | -0.000 (-0.009 to +0.008) |
  | Raw payment columns only | 0.390 | 0.305 | – |
  | Raw + card, card1 and email history | 0.387 | 0.318 | +0.013 (-0.014 to +0.039) |

  - **History features gave no measurable gain**, so they are not used anywhere else.
  - The raw-column rows were added after seeing the first three, to test whether the provider's own counts and time gaps (C, D and V columns) already covered the same ground. That is **not confirmed**: without those columns the gain is larger but still within noise, and validation did not improve.
  - Those provider columns matter a lot: without them, test PR-AUC falls from 0.51 to 0.31.
  - Limits: the card key is a guess, 37% of test payments have no earlier payment on the same key, the settings were not tuned, and each variant was trained once.
- **Data:** needs a Kaggle account and acceptance of the competition rules (non-commercial use, no redistribution). The files go in `data/raw/ieee/`, which git ignores. The served model is not affected.

**Follow-up to 7.3: repeated transactions removed, model v2.3 (done 2026-12-15)**
- **The problem was bigger than noted above.** 1,081 rows are exact copies, but the model never sees `Time`. Ignoring it, **9,144 rows repeat an earlier one** (19 frauds). Dropping only exact copies would still have left 3.3% of test rows with a twin in training; dropping all repeats leaves none.
- `src.train` now removes repeats before splitting (`--keep-duplicates` turns that off). The choice is saved in the model metadata, so `src.retrain` rebuilds each model's own split; models up to v2.1 keep theirs.
- **v2.3** (same settings as v2.1): test PR-AUC 0.824, precision 0.901, recall 0.777 (73 / 8 / 21). Time split: PR-AUC 0.78, precision 0.87, recall 74%.
- **Is it worse than v2.1 (0.879)? No.** Those are different test rows. Over 10 random splits ([report](reports/deduplication.md)), tested on the same clean rows, removing repeats changes PR-AUC by +0.002 ± 0.001. Single-split scores ranged from 0.81 to 0.89, so the honest headline is **0.852 ± 0.030**.
- **Caveat:** the XGBoost settings were tuned on the old split, so some of v2.3's test rows were used in that tuning.
- Version v2.2 is skipped because it was the rejected candidate of the 7.3 demo. v2.3 is the new default everywhere; docs updated.
- **Tests:** 5 new. 203 pass in the dev container; mypy is clean.

---

## Pre-push review (2026-12-10)

### Git history scan (all 12 commits at the time, including the baseline, then `4fd589c`)

| Checked for | Result |
|---|---|
| Dataset (`*.csv`) | ✅ never committed |
| Saved models (`*.joblib`, `models/`), `.env`, keys, Terraform state, MLflow store | ✅ never committed. The largest object in the whole history is a 108 KB chart |
| Real credentials (AWS keys, private keys, tokens) | ✅ none |
| **Demo passwords** | ⚠️ In the baseline and kept until they were removed in later phases: `***REMOVED***` and `***REMOVED***` (old `docker-compose.yml`), defaults `password` and `your-secret-api-key` (old `config.py`), example URLs like `postgresql://user:***REMOVED***@…` (old docs). They were never real secrets, and none is in the current files |
| **Personal information** | ⚠️ The Windows username `***USERNAME***` appears in paths inside `debug_output.txt`, `test_output.txt` and `tests_result.txt`. These are in the baseline only: UTF-16 files that git treats as binary, so a plain text search misses them. ⚠️ **All 12 commits** carry a personal Gmail address as author and committer |

Nothing has been pushed (no remotes, no tags), so the history can still be cleaned without affecting anyone.

**Clean-up done (Option A, chosen by the user):**

1. **Backup:** `..\fraud-detection-full-history-2026-12-10.bundle` (576 KB, all 13 commits including the review commit). Verified with `git bundle verify` and a test restore. It stays local and private, because it contains the original history.
2. **Repo identity:** `user.email` is set to the GitHub no-reply address for this repository. The review commit was already made with it.
3. **Rewrite** with `git filter-repo` 2.47.0:
   - removed `debug_output.txt`, `test_output.txt`, `tests_result.txt`, `metrics_output.txt`, `simulation_results.txt`, `tuning_results.txt` and `debug_import.py` from every commit
   - replaced the demo passwords, the `DB_PASSWORD` defaults, the `user:pass@` example URLs and the Windows username with `***REMOVED***` / `***USERNAME***` (which is why the table above shows those placeholders)
   - set every author and committer email to the no-reply address

   All 13 commits and their messages are kept; only the IDs changed (the baseline is now `c8e8a09`).
4. **Verification on a fresh clone** (`git clone --no-local`, every object):
   - 13 commits and 241 file versions scanned, including 7 binary files also decoded as UTF-16
   - every author and committer is the no-reply address
   - no usernames, Gmail addresses, demo passwords, keys, tokens, datasets or model files
   - none of the 13 pre-rewrite commit IDs exist any more; no tags or notes
   - the only 3 pattern hits were format strings in old `config.py` versions (`postgresql://{self.db_user}:{self.db_password}@...`), not credentials
5. **Not pushed.** When you're ready: add the GitHub remote and push `main` only. Never push the backup bundle.

### Model checks

- **Test ROC-AUC:** v2.1 **0.977** (validation 0.980); v2.0 was 0.975. Note that ROC-AUC is a weak guide here: logistic regression scores 0.984 with far worse PR-AUC (0.74).
- **Resampling:** none is used anywhere: no SMOTE, over- or undersampling, or sample weights in `src/`, `scripts/` or the requirements. Imbalance is handled by **class weighting** (`scale_pos_weight`), computed from training labels. Trees are fitted on train; early stopping, calibration and the threshold use validation; test is scored once.
  - Minor exception: `compare_models.py` computes its class-weight ratio once over train + validation before the CV folds. The effect is negligible because stratified folds share the same ratio.
- **Time-based split** (new `--split time` option and `scripts/time_split_evaluation.py`; [report](reports/time_split_evaluation.md)). Trained on hours 0–33 and tested on hours 40–48: **PR-AUC 0.80** (random split: 0.88), **recall 73%** (84%), precision 0.90 (0.93), ROC-AUC 0.983 (0.979). The random-split scores are optimistic. The fraud rate also shifts over time (0.21% → 0.10% → 0.13%). Model card and README updated.
- **Environment:** the venv now partly works (pandas, XGBoost and SHAP load; mypy and SQLAlchemy are still blocked by Smart App Control). 139 of 140 tests pass locally; the MLflow test needs SQLAlchemy and passes in the dev container.
