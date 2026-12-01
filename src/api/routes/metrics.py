"""Prometheus metrics and a JSON health-metrics endpoint."""

import time
from typing import Any, Dict, Iterable

import psutil
from fastapi import APIRouter, Depends, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from ...models.fraud_detector import FraudDetector
from ...utils.config import Config
from ..dependencies import get_config, get_fraud_detector, require_api_key

router = APIRouter()

# --- Metric definitions ----------------------------------------------------

prediction_counter = Counter(
    "fraud_predictions_total",
    "Total number of transactions scored",
    ["prediction_type", "result"],  # prediction_type: single|batch|explain, result: fraud|legit
)

prediction_histogram = Histogram(
    "fraud_prediction_duration_seconds",
    "Time spent scoring a request (whole batch for batch requests)",
    ["prediction_type"],
)

model_info_gauge = Gauge(
    "fraud_model_info",
    "Loaded model (value is 1 when loaded)",
    ["model_version", "is_trained"],
)

fraud_rate_gauge = Gauge(
    "fraud_detection_rate",
    "Share of scored transactions flagged as fraud since the process started",
)

api_requests_counter = Counter(
    "api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status_code"],  # endpoint is the route template, e.g. /api/v1/predict
)

api_request_duration = Histogram(
    "api_request_duration_seconds",
    "API request latency",
    ["method", "endpoint"],
)

active_connections_gauge = Gauge("active_connections", "Requests currently being processed")

feature_psi_gauge = Gauge(
    "fraud_feature_psi",
    "Population Stability Index of each feature: recent requests vs. training data (>0.2 = drift)",
    ["feature"],
)
score_psi_gauge = Gauge(
    "fraud_score_psi",
    "Population Stability Index of model scores: recent requests vs. validation data",
)
drift_window_gauge = Gauge("fraud_drift_window_samples", "Requests in the drift monitoring window")


def _sum_samples(metric, sample_name: str, **labels: str) -> float:
    """Sum one sample series across label combinations (optionally filtered by labels)."""
    return sum(
        sample.value
        for family in metric.collect()
        for sample in family.samples
        if sample.name == sample_name and all(sample.labels.get(k) == v for k, v in labels.items())
    )


# --- Recording helpers -----------------------------------------------------


def record_predictions(prediction_type: str, predictions: Iterable[int], duration: float) -> None:
    """Count each scored transaction and update the running fraud rate."""
    for is_fraud in predictions:
        prediction_counter.labels(
            prediction_type=prediction_type, result="fraud" if is_fraud else "legit"
        ).inc()
    prediction_histogram.labels(prediction_type=prediction_type).observe(duration)

    total = _sum_samples(prediction_counter, "fraud_predictions_total")
    fraud = _sum_samples(prediction_counter, "fraud_predictions_total", result="fraud")
    fraud_rate_gauge.set(fraud / total if total else 0.0)


def record_api_request(method: str, endpoint: str, status_code: int, duration: float) -> None:
    api_requests_counter.labels(method=method, endpoint=endpoint, status_code=str(status_code)).inc()
    api_request_duration.labels(method=method, endpoint=endpoint).observe(duration)


def update_active_connections(count: int) -> None:
    active_connections_gauge.set(count)


# --- Endpoints -------------------------------------------------------------


def update_drift_gauges(monitor: Any, min_samples: int) -> Dict[str, Any] | None:
    """Recompute PSI and refresh the drift gauges. Returns the drift summary.

    PSI is only exported once the window holds `min_samples` requests; with
    fewer, it is too noisy to alert on.
    """
    feature_psi_gauge.clear()
    if monitor is None:
        drift_window_gauge.set(0)
        score_psi_gauge.set(float("nan"))
        return None

    drift = monitor.compute()
    drift_window_gauge.set(drift["n_samples"])
    if drift["n_samples"] < min_samples:
        score_psi_gauge.set(float("nan"))
        return {**drift, "reported": False}

    for feature, value in drift["features"].items():
        feature_psi_gauge.labels(feature=feature).set(value)
    score_psi_gauge.set(drift["score"])
    return {**drift, "reported": True}


@router.get("/")
def get_metrics(
    request: Request,
    detector: FraudDetector = Depends(get_fraud_detector),
    config: Config = Depends(get_config),
) -> Response:
    """Prometheus scrape endpoint."""
    update_drift_gauges(getattr(request.app.state, "drift_monitor", None), config.drift_min_samples)
    model_info_gauge.clear()
    model_info_gauge.labels(
        model_version=detector.model_version if detector.is_trained else "none",
        is_trained=str(detector.is_trained).lower(),
    ).set(1 if detector.is_trained else 0)
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/health-metrics", dependencies=[Depends(require_api_key)])
def get_health_metrics(
    request: Request,
    detector: FraudDetector = Depends(get_fraud_detector),
    config: Config = Depends(get_config),
) -> Dict[str, Any]:
    """System, model, prediction and drift statistics as JSON."""
    drift = update_drift_gauges(getattr(request.app.state, "drift_monitor", None), config.drift_min_samples)
    memory = psutil.virtual_memory()
    total_predictions = _sum_samples(prediction_counter, "fraud_predictions_total")
    fraud_predictions = _sum_samples(prediction_counter, "fraud_predictions_total", result="fraud")
    duration_sum = _sum_samples(prediction_histogram, "fraud_prediction_duration_seconds_sum")
    duration_count = _sum_samples(prediction_histogram, "fraud_prediction_duration_seconds_count")

    return {
        "timestamp": time.time(),
        "system": {
            "cpu_percent": psutil.cpu_percent(interval=None),  # non-blocking
            "memory_percent": memory.percent,
            "memory_available_gb": round(memory.available / (1024**3), 2),
        },
        "model": {
            "model_loaded": detector.is_trained,
            "model_version": detector.model_version if detector.is_trained else None,
            "feature_count": len(detector.feature_names) if detector.feature_names else 0,
            "has_explainer": detector.explainer is not None,
            "threshold": detector.threshold,
        },
        "training": detector.training_metrics or {},
        "drift": (
            {"enabled": False}
            if drift is None
            else {
                "enabled": True,
                "window_samples": drift["n_samples"],
                "reported": drift["reported"],
                "score_psi": drift["score"] if drift["reported"] else None,
                "top_feature_psi": dict(sorted(drift["features"].items(), key=lambda kv: -kv[1])[:5])
                if drift["reported"]
                else {},
            }
        ),
        "api": {
            "total_predictions": total_predictions,
            "fraud_rate": fraud_predictions / total_predictions if total_predictions else 0.0,
            "avg_request_scoring_time_seconds": duration_sum / max(duration_count, 1),
        },
    }
