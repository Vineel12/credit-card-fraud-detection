"""Health check endpoints."""

from fastapi import APIRouter, Depends
from typing import Dict, Any
import time
import psutil
import platform

from ..dependencies import get_config, get_fraud_detector, require_api_key
from ...utils.config import Config
from ...models.fraud_detector import FraudDetector


router = APIRouter()


@router.get("/")
async def health_check() -> Dict[str, Any]:
    """Basic health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "service": "fraud-detection-api"
    }


@router.get("/ready")
async def readiness_check(
    detector: FraudDetector = Depends(get_fraud_detector)
) -> Dict[str, Any]:
    """Readiness check - ensures service is ready to serve requests."""
    is_ready = detector.is_trained
    
    return {
        "ready": is_ready,
        "model_loaded": detector.is_trained,
        "model_version": detector.model_version if detector.is_trained else None,
        "timestamp": time.time()
    }


@router.get("/live")
async def liveness_check() -> Dict[str, Any]:
    """Liveness check - ensures service is alive."""
    try:
        # Basic system checks. interval=None is non-blocking: it reports usage
        # since the previous call instead of sleeping for a second.
        cpu_percent = psutil.cpu_percent(interval=None)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        return {
            "alive": True,
            "system": {
                "cpu_percent": cpu_percent,
                "memory_percent": memory.percent,
                "memory_available_gb": round(memory.available / (1024**3), 2),
                "disk_percent": disk.percent,
                "platform": platform.platform()
            },
            "timestamp": time.time()
        }
    except Exception as e:
        return {
            "alive": False,
            "error": str(e),
            "timestamp": time.time()
        }


@router.get("/info", dependencies=[Depends(require_api_key)])
async def service_info(
    config: Config = Depends(get_config),
    detector: FraudDetector = Depends(get_fraud_detector)
) -> Dict[str, Any]:
    """Get service information and configuration."""
    return {
        "service": "fraud-detection-api",
        "version": "1.0.0",
        "model_info": detector.get_model_info(),
        "config": {
            "api_host": config.api_host,
            "api_port": config.api_port,
            "model_name": config.model_name,
            "fraud_threshold": detector.threshold,
            "enable_auth": config.enable_auth,
            "enable_metrics": config.enable_metrics
        },
        "endpoints": {
            "health": "/health/",
            "ready": "/health/ready",
            "live": "/health/live",
            "predict": "/api/v1/predict",
            "explain": "/api/v1/explain",
            "metrics": "/metrics/",
            "docs": "/docs"
        },
        "timestamp": time.time()
    }