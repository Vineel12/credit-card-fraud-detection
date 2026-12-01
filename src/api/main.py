"""FastAPI application for fraud detection service."""

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from .routes.health import router as health_router
from .routes.prediction import router as prediction_router
from .routes.metrics import router as metrics_router
from .middleware.logging import LoggingMiddleware
from .middleware.security import SecurityMiddleware
from .middleware.monitoring import MonitoringMiddleware
from .dependencies import set_fraud_detector, set_config, require_api_key
from ..models.fraud_detector import FraudDetector
from ..utils.config import Config, setup_logging


logger = logging.getLogger(__name__)

# API keys that must never be accepted as real secrets.
PLACEHOLDER_API_KEYS = {"", "your-secret-api-key", "your-secret-api-key-change-this"}


def validate_security_config(config: Config) -> None:
    """Refuse to start with auth enabled but no real API key configured."""
    if config.enable_auth and config.api_key in PLACEHOLDER_API_KEYS:
        raise RuntimeError(
            "ENABLE_AUTH=true but API_KEY is empty or still the placeholder value. "
            "Set API_KEY to a real secret."
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    config = Config()
    setup_logging(config)
    validate_security_config(config)
    logger.info("Starting Fraud Detection API (auth %s)...",
                "enabled" if config.enable_auth else "DISABLED")

    set_config(config)

    fraud_detector = FraudDetector(config)
    set_fraud_detector(fraud_detector)

    try:
        fraud_detector.load_model()
        logger.info("Pre-trained model loaded successfully")
    except FileNotFoundError:
        logger.warning("No pre-trained model found. Model needs to be trained.")
    except Exception:
        logger.exception("Error loading model")

    logger.info("Fraud Detection API started successfully")
    yield
    logger.info("Shutting down Fraud Detection API...")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="Fraud Detection API",
        description="Advanced ML-powered fraud detection system with real-time predictions and explainability",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Add middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production (Phase 3.7)
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["*"],  # Configure appropriately for production (Phase 3.7)
    )

    # Custom middleware
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(SecurityMiddleware)
    app.add_middleware(MonitoringMiddleware)

    # Include routers. Prediction endpoints require an API key when
    # ENABLE_AUTH=true; health and metrics routes opt in individually.
    app.include_router(health_router, prefix="/health", tags=["Health"])
    app.include_router(
        prediction_router,
        prefix="/api/v1",
        tags=["Prediction"],
        dependencies=[Depends(require_api_key)],
    )
    app.include_router(metrics_router, prefix="/metrics", tags=["Metrics"])

    # Global exception handler: log the details, never send them to the client.
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        request_id = getattr(request.state, "request_id", None)
        logger.error("Unhandled exception (request_id=%s)", request_id, exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "request_id": request_id},
        )

    return app


# Create the app instance
app = create_app()


if __name__ == "__main__":
    config = Config()
    uvicorn.run(
        "src.api.main:app",
        host=config.api_host,
        port=config.api_port,
        workers=config.api_workers,
        log_level=config.log_level.lower(),
        reload=config.api_debug,
    )
