# API reference

The interactive docs at **`/docs`** (Swagger UI) and **`/redoc`** are generated from the code and always match it. This page explains the endpoints in plain terms and shows real responses from model v2.1.

Base URL locally: `http://localhost:8000`

## Endpoints

| Method | Path | Auth¹ | Rate limit² | Purpose |
|---|---|---|---|---|
| POST | `/api/v1/predict` | ✅ | 100/min | Score one transaction |
| POST | `/api/v1/predict/batch` | ✅ | 20/min | Score 1–1000 transactions |
| POST | `/api/v1/explain` | ✅ | 100/min³ | Score one transaction and explain it with SHAP |
| GET | `/api/v1/predictions` | ✅ | — | Stored predictions, newest first (review queue) |
| GET | `/api/v1/predictions/{prediction_id}` | ✅ | — | One stored prediction with its feedback |
| POST | `/api/v1/feedback` | ✅ | — | Record an analyst's verdict (fraud / legitimate) |
| GET | `/api/v1/feedback/stats` | ✅ | — | Model decisions vs. analyst verdicts |
| GET | `/api/v1/admin/models` | 🔑 admin | — | Model versions, the one being served, recent changes |
| POST | `/api/v1/admin/models/{version}/activate` | 🔑 admin | — | Switch the served model without a restart |
| GET | `/health/` | — | — | Liveness: the process is up |
| GET | `/health/live` | — | — | Liveness with CPU and memory usage |
| GET | `/health/ready` | — | — | Readiness: **200** once a model is loaded, **503** otherwise |
| GET | `/health/info` | ✅ | — | Version, model info and (non-secret) settings |
| GET | `/metrics/` | — | — | Prometheus metrics (blocked at the load balancer on AWS) |
| GET | `/metrics/health-metrics` | ✅ | — | JSON summary: system, model, training metrics, drift |
| GET | `/docs`, `/redoc`, `/openapi.json` | — | — | API documentation |

¹ Only when `ENABLE_AUTH=true`: send the key in the `X-API-Key` header. 🔑 admin = always protected by a separate key, `ADMIN_API_KEY`, sent as `X-Admin-Key`; without that setting the admin endpoints return 403.
² Per client (API key, or IP when no key is sent) per minute; configurable, `0` disables. Each worker process counts separately.
³ `/predict` and `/explain` share one budget.

## Request format

Every transaction has the 30 columns of the training data. `Time` is accepted for compatibility, but v2.0 and later ignore it.

```json
{"Time": 0.0, "V1": -1.3598, "V2": -0.0728, "V3": 2.5363, "V4": 1.3782, "V5": -0.3383, "V6": 0.4624,
 "V7": 0.2396, "V8": 0.0987, "V9": 0.3638, "V10": 0.0908, "V11": -0.5516, "V12": -0.6178, "V13": -0.9914,
 "V14": -0.3112, "V15": 1.4682, "V16": -0.4704, "V17": 0.208, "V18": 0.0258, "V19": 0.404, "V20": 0.2514,
 "V21": -0.0183, "V22": 0.2778, "V23": -0.1105, "V24": 0.0669, "V25": 0.1285, "V26": -0.1891,
 "V27": 0.1336, "V28": -0.0211, "Amount": 149.62}
```

Validation rules (violations return **422**):

- all 30 fields are required, and must be numbers
- `Amount` must be at least 0
- `NaN` and `Infinity` are rejected
- unknown fields are rejected, which catches typos

## `POST /api/v1/predict`

```bash
curl -X POST http://localhost:8000/api/v1/predict \
     -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" \
     -d @transaction.json
```

```json
{
  "prediction_id": "88b56f4c-79ec-47ba-bfe6-0666f719dd63",
  "is_fraud": false,
  "fraud_probability": 0.000595788128966079,
  "confidence_score": 0.9994042118710339,
  "model_version": "v2.1",
  "processing_time_ms": 5.62,
  "timestamp": 1796130731.52,
  "threshold_used": 0.19326687626087782
}
```

| Field | Meaning |
|---|---|
| `is_fraud` | `fraud_probability >= threshold_used` |
| `fraud_probability` | **Calibrated** probability of fraud (Platt scaling, v2.1+): 0.9 means about a 90% chance. Models before v2.1 return uncalibrated scores |
| `confidence_score` | `max(p, 1 - p)` |
| `threshold_used` | The threshold saved with the model, unless the `FRAUD_THRESHOLD` setting overrides it |

## `POST /api/v1/predict/batch`

Body: `{"transactions": [ <transaction>, ... ]}` with 1–1000 items.

```json
{
  "prediction_id": "6b5a5db1-8a4c-4bba-9685-2fe5b7f7f5eb",
  "predictions": [
    {"prediction_id": "6b5a5db1-8a4c-4bba-9685-2fe5b7f7f5eb_0", "is_fraud": false, "fraud_probability": 0.000596,
     "confidence_score": 0.999404, "model_version": "v2.1", "processing_time_ms": 0.0, "timestamp": 1796130731.60,
     "threshold_used": 0.19326687626087782}
  ],
  "total_transactions": 2,
  "fraud_count": 0,
  "processing_time_ms": 3.25,
  "timestamp": 1796125113.303728
}
```

Per-item `processing_time_ms` is 0. The batch total is reported at the top level.

## `POST /api/v1/explain?num_features=5`

Same body as `/predict`. `num_features` (1–50, default 5) is how many top contributors to return.

```json
{
  "prediction_id": "7e1be179-8c9d-4bbb-a224-f4bd89f3a664",
  "prediction": { "...": "same fields as /predict" },
  "explanation": {
    "expected_value": 2.619199275970459,
    "feature_names": ["V1", "V2", "V3", "..."],
    "shap_values": [0.0291, 0.1401, -1.5586, "..."]
  },
  "top_features": [
    {"feature": "V14", "value": -0.3112, "shap_value": -2.4838, "importance": 2.4838},
    {"feature": "V3",  "value": 2.5363,  "shap_value": -1.5586, "importance": 1.5586},
    {"feature": "V27", "value": 0.1336,  "shap_value": -1.1402, "importance": 1.1402}
  ]
}
```

SHAP values are in **log-odds** of the model's **raw (uncalibrated) score**: `sigmoid(expected_value + sum(shap_values))` is the raw score, and `fraud_probability` is that score after Platt calibration. Positive values push towards fraud, negative values towards legitimate. Here `V14`, `V3` and `V27` all push this transaction towards "legitimate".

`expected_value` is the explainer's baseline. Because of the heavy fraud weighting used in training, it is **not** the average prediction (average transactions sit near -12 log-odds), so compare features with each other rather than with the baseline.

## Review and feedback

Every scored transaction (from `/predict`, `/predict/batch` and `/explain`) is stored in the prediction store (SQLite, `data/predictions.db`) with its input and the model's decision. Analysts can then confirm or correct each decision. The verdicts show how the model really performs on reviewed cases, and they become training data for retraining.

**Review queue** - flagged transactions nobody has reviewed yet:

```bash
curl "http://localhost:8000/api/v1/predictions?flagged_only=true&unlabelled_only=true&limit=20"
```

Filters: `limit` (1–500, default 50), `offset`, `flagged_only`, `unlabelled_only`, `min_probability` (0–1). Each item has the stored fields of the prediction, the full `transaction`, and `feedback` (`null` until reviewed).

**Record a verdict** (`201`; sending a new verdict for the same prediction replaces the old one):

```bash
curl -X POST http://localhost:8000/api/v1/feedback -H "Content-Type: application/json" \
     -d '{"prediction_id": "88b56f4c-...", "is_fraud": true, "analyst": "ana", "note": "chargeback received"}'
```

`404` if the `prediction_id` is unknown. `503` on all review endpoints when the store is disabled (`PREDICTION_STORE_ENABLED=false`).

**How the model compares with analysts** - `GET /api/v1/feedback/stats`:

```json
{
  "predictions": 1250,
  "overall": {"labelled": 40, "confusion_matrix": {"tp": 18, "fp": 2, "fn": 3, "tn": 17}, "precision": 0.9, "recall": 0.857},
  "by_model_version": {"v2.1": {"labelled": 40, "...": "..."}}
}
```

These numbers are only as representative as the reviewed sample: analysts mostly review flagged transactions, so precision is measured well and recall poorly.

## Model administration

The registry file `models/registry.json` records which model version is active and every change. Each API process re-reads it every `MODEL_RELOAD_INTERVAL` seconds (default 30), so a change reaches every worker and container sharing the `models/` folder without a restart.

```bash
curl -H "X-Admin-Key: $ADMIN_API_KEY" http://localhost:8000/api/v1/admin/models
```

returns the versions with their test metrics, the version this process is `serving`, the `registry_active` version, and recent `events`.

```bash
curl -X POST -H "X-Admin-Key: $ADMIN_API_KEY" -H "Content-Type: application/json" \
     -d '{"reason": "roll back after alert", "by": "ana"}' \
     http://localhost:8000/api/v1/admin/models/v2.0/activate
```

The new version is loaded completely before it replaces the old one. Requests already running finish on the old model. The responses:

| Status | Meaning |
|---|---|
| 200 | Switched. The body is the new status |
| 404 | The version has no model files |
| 422 | The files exist but couldn't be loaded. The current model keeps serving, and the registry is unchanged |

The same works from the command line: `python -m src.models.registry list` and `python -m src.models.registry activate v2.0 --reason "..."`.

## Health

```json
GET /health/        → 200 {"status": "healthy", "service": "fraud-detection-api", "version": "2.0.0", "timestamp": ...}
GET /health/ready   → 200 {"ready": true, "model_version": "v2.1", "timestamp": ...}
                    → 503 {"ready": false, "model_version": null, ...}   when no model is loaded
```

Use `/health/` for liveness probes and `/health/ready` for load-balancer and readiness checks.

## Errors

| Status | When | Body |
|---|---|---|
| 401 | Auth enabled and the key is missing or wrong | `{"detail": "API key required"}` / `{"detail": "Invalid API key"}` |
| 422 | Invalid input | `{"detail": [{"loc": ["body", "Amount"], "msg": "Input should be greater than or equal to 0", "type": "greater_than_equal"}]}` |
| 429 | Rate limit exceeded | `{"detail": "Rate limit exceeded"}` plus a `Retry-After` header (seconds) |
| 500 | Unexpected server error | `{"detail": "Internal server error", "request_id": "..."}`. Details are only in the server logs |
| 503 | No model loaded, or no SHAP explainer | `{"detail": "Model is not loaded"}` |

422 responses never echo the submitted values back.

## Headers

| Header | Direction | Meaning |
|---|---|---|
| `X-API-Key` | request | API key, when `ENABLE_AUTH=true` |
| `X-Request-ID` | both | A short ID you send (letters, digits, `-`, `_`, up to 64 chars) is reused; otherwise one is generated. It appears in logs and the audit log, so quote it when reporting a problem. |
| `X-Process-Time-Ms` | response | Server-side processing time |
| `X-RateLimit-Limit`, `X-RateLimit-Remaining` | response | Rate-limit budget on rate-limited endpoints |
| `X-Admin-Key` | request | Admin key for `/api/v1/admin/*` |

## Python example

```python
import requests

API = "http://localhost:8000"
headers = {"X-API-Key": "your-key"}  # only needed when ENABLE_AUTH=true

transaction = {"Time": 0, **{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 42.0}
r = requests.post(f"{API}/api/v1/predict", json=transaction, headers=headers, timeout=5)
r.raise_for_status()
result = r.json()
print(result["is_fraud"], result["fraud_probability"], r.headers["X-Request-ID"])
```

## Prometheus metrics (`/metrics/`)

| Metric | Type | Labels |
|---|---|---|
| `fraud_predictions_total` | counter | `prediction_type` (single, batch, explain), `result` (fraud, legit) |
| `fraud_prediction_duration_seconds` | histogram | `prediction_type` |
| `fraud_detection_rate` | gauge | — share flagged since the process started |
| `fraud_model_info` | gauge | `model_version`, `is_trained`; 1 when a model is loaded |
| `fraud_feature_psi` | gauge | `feature`; drift vs. training data, reported after `DRIFT_MIN_SAMPLES` requests |
| `fraud_score_psi` | gauge | — score drift vs. validation data |
| `fraud_drift_window_samples` | gauge | — requests currently in the drift window |
| `api_requests_total` | counter | `method`, `endpoint` (route template), `status_code` |
| `api_request_duration_seconds` | histogram | `method`, `endpoint` |
| `active_connections` | gauge | — requests in flight |
