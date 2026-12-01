"""Metrics endpoint for Prometheus monitoring."""

from fastapi import APIRouter, Response, Depends
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
import time

from ..dependencies import get_fraud_detector, get_config, require_api_key
from ...models.fraud_detector import FraudDetector
from ...utils.config import Config


router = APIRouter()

# Prometheus metrics
prediction_counter = Counter(
    'fraud_predictions_total',
    'Total number of fraud predictions',
    ['prediction_type', 'result']
)

prediction_histogram = Histogram(
    'fraud_prediction_duration_seconds',
    'Time spent on fraud predictions',
    ['prediction_type']
)

model_info_gauge = Gauge(
    'fraud_model_info',
    'Information about the fraud detection model',
    ['model_version', 'is_trained']
)

fraud_rate_gauge = Gauge(
    'fraud_detection_rate',
    'Current fraud detection rate'
)

api_requests_counter = Counter(
    'api_requests_total',
    'Total API requests',
    ['method', 'endpoint', 'status_code']
)

active_connections_gauge = Gauge(
    'active_connections',
    'Number of active connections'
)


@router.get("/")
async def get_metrics(
    detector: FraudDetector = Depends(get_fraud_detector),
    config: Config = Depends(get_config)
):
    """Prometheus metrics endpoint."""
    # Update model info gauge
    if detector.is_trained:
        model_info_gauge.labels(
            model_version=detector.model_version,
            is_trained="true"
        ).set(1)
    else:
        model_info_gauge.labels(
            model_version="none",
            is_trained="false"
        ).set(0)
    
    # Generate metrics
    metrics_data = generate_latest()
    
    return Response(
        content=metrics_data,
        media_type=CONTENT_TYPE_LATEST
    )


@router.get("/health-metrics", dependencies=[Depends(require_api_key)])
async def get_health_metrics(
    detector: FraudDetector = Depends(get_fraud_detector)
):
    """Custom health metrics in JSON format."""
    import psutil
    
    # System metrics (non-blocking, see health.py)
    cpu_percent = psutil.cpu_percent(interval=None)
    memory = psutil.virtual_memory()
    
    # Model metrics
    model_metrics = {
        "model_loaded": detector.is_trained,
        "model_version": detector.model_version if detector.is_trained else None,
        "feature_count": len(detector.feature_names) if detector.feature_names else 0,
        "has_explainer": detector.explainer is not None
    }
    
    # Training metrics (if available)
    training_metrics = detector.training_metrics if detector.training_metrics else {}
    
    # Labelled metrics have no single value, so sum their samples instead of
    # reading private prometheus_client attributes.
    total_predictions = _sum_samples(prediction_counter, "fraud_predictions_total")
    prediction_time_sum = _sum_samples(prediction_histogram, "fraud_prediction_duration_seconds_sum")
    prediction_count = _sum_samples(prediction_histogram, "fraud_prediction_duration_seconds_count")

    return {
        "timestamp": time.time(),
        "system": {
            "cpu_percent": cpu_percent,
            "memory_percent": memory.percent,
            "memory_available_gb": round(memory.available / (1024**3), 2)
        },
        "model": model_metrics,
        "training": training_metrics,
        "api": {
            "total_predictions": total_predictions,
            "avg_prediction_time": prediction_time_sum / max(prediction_count, 1)
        }
    }


def _sum_samples(metric, sample_name: str) -> float:
    """Sum one sample series across all label combinations of a metric."""
    return sum(
        sample.value
        for family in metric.collect()
        for sample in family.samples
        if sample.name == sample_name
    )


# Utility functions for updating metrics
def record_prediction(prediction_type: str, result: str, duration: float):
    """Record a prediction in metrics."""
    prediction_counter.labels(prediction_type=prediction_type, result=result).inc()
    prediction_histogram.labels(prediction_type=prediction_type).observe(duration)


def record_api_request(method: str, endpoint: str, status_code: int):
    """Record an API request in metrics."""
    api_requests_counter.labels(
        method=method,
        endpoint=endpoint,
        status_code=str(status_code)
    ).inc()


def update_fraud_rate(rate: float):
    """Update the fraud detection rate gauge."""
    fraud_rate_gauge.set(rate)


def update_active_connections(count: int):
    """Update the active connections gauge."""
    active_connections_gauge.set(count)