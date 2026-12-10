"""FastAPI dependencies. Shared objects live on ``app.state`` (set in the lifespan)."""

import hmac
import logging
import time
from collections import deque
from typing import Deque, Dict

from fastapi import Depends, HTTPException, Request, Response, Security
from fastapi.security import APIKeyHeader

from ..models.fraud_detector import FraudDetector
from ..storage.prediction_store import PredictionStore
from ..utils.config import Config
from .audit import AuditLogger

logger = logging.getLogger(__name__)

# auto_error=False so we can return our own 401 (and skip the check when auth is off)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_config(request: Request) -> Config:
    return request.app.state.config


def get_fraud_detector(request: Request) -> FraudDetector:
    detector: FraudDetector | None = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(status_code=503, detail="Fraud detector not initialized")
    return detector


def get_trained_detector(detector: FraudDetector = Depends(get_fraud_detector)) -> FraudDetector:
    if not detector.is_trained:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return detector


def get_audit_logger(request: Request) -> AuditLogger:
    return request.app.state.audit_logger


def get_prediction_store(request: Request) -> PredictionStore:
    store: PredictionStore | None = getattr(request.app.state, "prediction_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="Prediction store is disabled (PREDICTION_STORE_ENABLED)")
    return store


def require_api_key(
    api_key: str | None = Security(api_key_header),
    config: Config = Depends(get_config),
) -> None:
    """Reject with 401 unless auth is disabled or the key matches (constant-time compare)."""
    if not config.enable_auth:
        return

    if not api_key:
        raise HTTPException(
            status_code=401, detail="API key required", headers={"WWW-Authenticate": "APIKey"}
        )

    expected = config.api_key.get_secret_value().encode("utf-8")
    if not hmac.compare_digest(api_key.encode("utf-8"), expected):
        logger.warning("Rejected request with invalid API key")
        raise HTTPException(status_code=401, detail="Invalid API key", headers={"WWW-Authenticate": "APIKey"})


admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)


def require_admin_key(
    admin_key: str | None = Security(admin_key_header),
    config: Config = Depends(get_config),
) -> None:
    """Admin endpoints are always protected, independent of ENABLE_AUTH."""
    expected = config.admin_api_key.get_secret_value()
    if not expected:
        raise HTTPException(status_code=403, detail="Admin endpoints are disabled (set ADMIN_API_KEY)")
    if not admin_key:
        raise HTTPException(
            status_code=401, detail="Admin key required", headers={"WWW-Authenticate": "APIKey"}
        )
    if not hmac.compare_digest(admin_key.encode("utf-8"), expected.encode("utf-8")):
        logger.warning("Rejected request with invalid admin key")
        raise HTTPException(
            status_code=401, detail="Invalid admin key", headers={"WWW-Authenticate": "APIKey"}
        )


class RateLimiter:
    """Sliding one-minute window per client, kept in memory on ``app.state``.

    Clients are identified by API key when one is sent, otherwise by IP.
    Each worker process keeps its own counts, so the effective limit is
    ``limit x workers``; use a shared store (e.g. Redis) if that matters.
    """

    WINDOW_SECONDS = 60.0

    def __init__(self, name: str, setting: str):
        self.name = name  # bucket group, e.g. "predict"
        self.setting = setting  # Config field holding the per-minute limit

    async def __call__(
        self,
        request: Request,
        response: Response,
        config: Config = Depends(get_config),
        api_key: str | None = Security(api_key_header),
    ) -> None:
        limit: int = getattr(config, self.setting)
        if limit <= 0:
            return

        client = f"key:{api_key}" if api_key else f"ip:{request.client.host if request.client else 'unknown'}"
        buckets: Dict[str, Deque[float]] = request.app.state.rate_limit_buckets
        hits = buckets.setdefault(f"{self.name}|{client}", deque())

        now = time.monotonic()
        while hits and now - hits[0] >= self.WINDOW_SECONDS:
            hits.popleft()

        if len(hits) >= limit:
            retry_after = int(self.WINDOW_SECONDS - (now - hits[0])) + 1
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(limit),
                    "X-RateLimit-Remaining": "0",
                },
            )

        hits.append(now)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(limit - len(hits))


predict_rate_limit = RateLimiter("predict", "rate_limit_per_minute")
batch_rate_limit = RateLimiter("batch", "rate_limit_batch_per_minute")
