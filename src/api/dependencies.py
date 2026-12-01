"""Dependencies for FastAPI application."""

from typing import Generator
from fastapi import HTTPException

from ..models.fraud_detector import FraudDetector
from ..utils.config import Config


# Global instances
_fraud_detector: FraudDetector = None
_config: Config = None


def get_fraud_detector() -> FraudDetector:
    """Dependency to get fraud detector instance."""
    global _fraud_detector
    if _fraud_detector is None:
        raise HTTPException(status_code=503, detail="Fraud detector not initialized")
    return _fraud_detector


def get_config() -> Config:
    """Dependency to get configuration."""
    global _config
    if _config is None:
        raise HTTPException(status_code=503, detail="Configuration not initialized")
    return _config


def set_fraud_detector(detector: FraudDetector) -> None:
    """Set the global fraud detector instance."""
    global _fraud_detector
    _fraud_detector = detector


def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config