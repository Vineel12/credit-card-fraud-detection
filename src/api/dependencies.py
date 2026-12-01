"""Dependencies for FastAPI application."""

import hmac
import logging
from typing import Optional

from fastapi import Depends, HTTPException, Security
from fastapi.security import APIKeyHeader

from ..models.fraud_detector import FraudDetector
from ..utils.config import Config


logger = logging.getLogger(__name__)

# Global instances
_fraud_detector: Optional[FraudDetector] = None
_config: Optional[Config] = None

# Header used for API-key authentication. auto_error=False so we can return
# our own 401 message (and skip the check entirely when auth is disabled).
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_fraud_detector() -> FraudDetector:
    """Dependency to get fraud detector instance."""
    if _fraud_detector is None:
        raise HTTPException(status_code=503, detail="Fraud detector not initialized")
    return _fraud_detector


def get_config() -> Config:
    """Dependency to get configuration."""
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


def require_api_key(
    api_key: Optional[str] = Security(api_key_header),
    config: Config = Depends(get_config),
) -> None:
    """Reject the request with 401 unless auth is disabled or the key matches.

    Uses a constant-time comparison to avoid timing attacks.
    """
    if not config.enable_auth:
        return

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="API key required",
            headers={"WWW-Authenticate": "APIKey"},
        )

    if not hmac.compare_digest(api_key.encode("utf-8"), config.api_key.encode("utf-8")):
        logger.warning("Rejected request with invalid API key")
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "APIKey"},
        )
