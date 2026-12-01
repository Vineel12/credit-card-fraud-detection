"""Health check endpoints."""

import time
from typing import Any, Dict

import psutil
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ... import __version__
from ...models.fraud_detector import FraudDetector
from ...utils.config import Config
from ..dependencies import get_config, get_fraud_detector, require_api_key

router = APIRouter()

SERVICE_NAME = "fraud-detection-api"


@router.get("/")
def health_check() -> Dict[str, Any]:
    """Basic health check: the process is up and answering."""
    return {"status": "healthy", "service": SERVICE_NAME, "version": __version__, "timestamp": time.time()}


@router.get("/ready")
def readiness_check(detector: FraudDetector = Depends(get_fraud_detector)) -> JSONResponse:
    """Readiness probe: 200 once a model is loaded, otherwise 503 (keeps traffic away)."""
    body = {
        "ready": detector.is_trained,
        "model_version": detector.model_version if detector.is_trained else None,
        "timestamp": time.time(),
    }
    return JSONResponse(body, status_code=200 if detector.is_trained else 503)


@router.get("/live")
def liveness_check() -> Dict[str, Any]:
    """Liveness probe with basic resource usage."""
    memory = psutil.virtual_memory()
    return {
        "alive": True,
        "system": {
            "cpu_percent": psutil.cpu_percent(interval=None),  # non-blocking
            "memory_percent": memory.percent,
            "memory_available_gb": round(memory.available / (1024**3), 2),
        },
        "timestamp": time.time(),
    }


@router.get("/info", dependencies=[Depends(require_api_key)])
def service_info(
    config: Config = Depends(get_config),
    detector: FraudDetector = Depends(get_fraud_detector),
) -> Dict[str, Any]:
    """Service, model and (non-secret) configuration details."""
    return {
        "service": SERVICE_NAME,
        "version": __version__,
        "model_info": detector.get_model_info(),
        "config": {
            "model_name": config.model_name,
            "model_version": config.model_version,
            "fraud_threshold": detector.threshold,
            "enable_auth": config.enable_auth,
            "enable_metrics": config.enable_metrics,
            "audit_log_enabled": config.audit_log_enabled,
            "rate_limit_per_minute": config.rate_limit_per_minute,
            "rate_limit_batch_per_minute": config.rate_limit_batch_per_minute,
        },
        "endpoints": {
            "health": "/health/",
            "ready": "/health/ready",
            "live": "/health/live",
            "predict": "/api/v1/predict",
            "predict_batch": "/api/v1/predict/batch",
            "explain": "/api/v1/explain",
            "metrics": "/metrics/",
            "docs": "/docs",
        },
        "timestamp": time.time(),
    }
