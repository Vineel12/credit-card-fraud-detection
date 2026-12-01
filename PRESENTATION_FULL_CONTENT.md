# 📊 Enterprise Fraud Detection — Ultra‑Condensed

10-slide outline capturing problem, data, modeling, API, monitoring, deployment, and business value.

## 1) Problem & Goal
- Scale: ~$28B/yr card fraud; latency SLO < 100 ms.
- Baseline rules ≈60% recall; target ≥95% with low false positives.
- Data: 284,807×31; fraud 0.172% (1:577).
- KPIs: recall/precision (PR-AUC), p95 latency, cost saved.

## 2) Data & Constraints
- Clean but highly imbalanced; PCA-anonymized features.
- Stratified splits; memory/throughput profiling for prod.
- Privacy & compliance requirements.

## 3) EDA Highlights
- Amount/time distributions differ in fraud vs legit.
- Correlations/redundancy; trees capture interactions.

## 4) Models & Evaluation
- Tried: Logistic (balanced), RandomForest (class_weight), XGBoost (scale_pos_weight), IsolationForest.
- Metrics: ROC-AUC, PR-AUC, Precision, Recall, F1 via stratified CV.

## 5) Best Model (XGBoost)
- Tuned depth, learning rate, subsample, colsample, scale_pos_weight≈577.
- ROC-AUC ≈ 0.99; threshold tuning to trade recall vs precision.
- SHAP-ready training for explainability.

## 6) Real‑Time Scoring & Streams
- FastAPI + Uvicorn for sync scoring; Kafka for streaming ingestion.
- Consumer scores events; alerts topic for flagged transactions.
- Endpoints: /predict, /explain; p95 target < 100 ms.

```python
@app.post("/predict")
async def predict(tx: Tx):
    p = model.predict_proba([to_features(tx)])[0, 1]
    return {"prob": float(p), "is_fraud": p >= thr}
```

## 7) Explainability (SHAP)
- TreeExplainer for local/global views; top‑k feature impacts.
- Auditability for investigators and regulators.

## 8) Monitoring & Compliance
- Prometheus metrics (prediction counts, latency histograms); structured JSON logs.
- SLOs: p50/p95 latency, error rate; drift indicators, business KPIs.
- Health/metrics endpoints for probes and dashboards.

## 9) Deployment
- Dockerized; ECS/Fargate or Kubernetes; CI/CD: build → scan → deploy.
- Secrets via SSM/Secrets Manager; blue/green or canary rollouts.
- Autoscale on CPU/latency; slim images for fast cold starts.

## 10) Business Impact & Roadmap
- ROI: fewer manual reviews, higher fraud prevention, faster resolution.
- Near‑term: autoscaling, Avro/Protobuf + schema registry, monitoring hardening.
- Mid‑term: retraining cadence, drift handling, AutoML/federated learning.

```python
savings = daily_tx * (manual_cost - ai_cost)
```

Assets (for slides): class distribution, ROC curves, confusion matrix, SHAP beeswarm, cloud architecture, ROI chart.

Presenter notes: lead with dollar impact and latency; emphasize explainability/compliance; show SLOs & deployment maturity.
