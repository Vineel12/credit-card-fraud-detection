"""FastAPI application for the fraud detection service.

Run with:  uvicorn src.api.main:app   (or: python -m src.api.main)
"""

import asyncio
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from .. import __version__
from ..storage.prediction_store import PredictionStore
from ..utils.config import Config
from ..utils.logging import setup_logging
from .audit import AuditLogger
from .dependencies import require_admin_key, require_api_key
from .middleware.logging import LoggingMiddleware
from .middleware.monitoring import MonitoringMiddleware
from .middleware.security import SecurityMiddleware
from .model_manager import ModelManager
from .routes.admin import router as admin_router
from .routes.health import router as health_router
from .routes.metrics import router as metrics_router
from .routes.prediction import router as prediction_router
from .routes.review import router as review_router

logger = logging.getLogger(__name__)

# API keys that must never be accepted as real secrets.
PLACEHOLDER_API_KEYS = {"", "your-secret-api-key", "your-secret-api-key-change-this"}


def validate_security_config(config: Config) -> None:
    """Refuse to start with auth enabled but no real API key configured."""
    if config.enable_auth and config.api_key.get_secret_value() in PLACEHOLDER_API_KEYS:
        raise RuntimeError(
            "ENABLE_AUTH=true but API_KEY is empty or still the placeholder value. "
            "Set API_KEY to a real secret."
        )
    admin_key = config.admin_api_key.get_secret_value()
    if admin_key and admin_key in PLACEHOLDER_API_KEYS:
        raise RuntimeError("ADMIN_API_KEY is a placeholder value. Set a real secret or leave it empty.")
    if admin_key and admin_key == config.api_key.get_secret_value():
        raise RuntimeError("ADMIN_API_KEY must differ from API_KEY.")


async def poll_registry(manager: ModelManager, interval: int) -> None:
    """Hot reload: switch models when models/registry.json names a new active version."""
    while True:
        await asyncio.sleep(interval)
        try:
            await asyncio.to_thread(manager.sync_with_registry)
        except Exception:
            logger.exception("Model registry check failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and shared services onto app.state."""
    config: Config = app.state.config
    config.ensure_dirs()
    setup_logging(config.log_level, config.log_format, config.logs_dir / "fraud_detection.log")
    validate_security_config(config)
    logger.info(
        "Starting Fraud Detection API", extra={"version": __version__, "auth_enabled": config.enable_auth}
    )

    manager = ModelManager(app, config)
    manager.startup()
    app.state.model_manager = manager
    app.state.audit_logger = AuditLogger(config.resolved_audit_log_path, config.audit_log_enabled)
    app.state.rate_limit_buckets = {}
    app.state.prediction_store = None
    if config.prediction_store_enabled:
        app.state.prediction_store = PredictionStore(config.resolved_prediction_store_path)

    poller = None
    if config.model_reload_interval > 0:
        poller = asyncio.create_task(poll_registry(manager, config.model_reload_interval))

    yield
    if poller is not None:
        poller.cancel()
    if app.state.prediction_store is not None:
        app.state.prediction_store.close()
    logger.info("Shutting down Fraud Detection API")


def create_app(config: Config | None = None) -> FastAPI:
    """Build the FastAPI app. Pass a Config in tests; by default it is read from the environment."""
    config = config or Config()

    app = FastAPI(
        title="Fraud Detection API",
        description="ML-powered fraud detection with real-time predictions and SHAP explanations",
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    app.state.config = config

    # Middleware: the last one added runs first, so LoggingMiddleware wraps
    # everything and every log line carries the request ID.
    if config.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.cors_origins,
            allow_credentials="*" not in config.cors_origins,  # browsers reject "*" with credentials
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=config.allowed_hosts)
    app.add_middleware(SecurityMiddleware)
    app.add_middleware(MonitoringMiddleware)
    app.add_middleware(LoggingMiddleware)

    # Prediction endpoints require an API key when ENABLE_AUTH=true;
    # health and metrics routes opt in individually.
    app.include_router(health_router, prefix="/health", tags=["Health"])
    app.include_router(
        prediction_router, prefix="/api/v1", tags=["Prediction"], dependencies=[Depends(require_api_key)]
    )
    app.include_router(
        review_router, prefix="/api/v1", tags=["Review"], dependencies=[Depends(require_api_key)]
    )
    app.include_router(
        admin_router, prefix="/api/v1/admin", tags=["Admin"], dependencies=[Depends(require_admin_key)]
    )
    if config.enable_metrics:
        app.include_router(metrics_router, prefix="/metrics", tags=["Metrics"])

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        """422 without echoing the raw input back.

        The default handler includes the offending input, which breaks JSON
        encoding for NaN/inf values (turning a 422 into a 500).
        """
        errors = [
            {"loc": list(err.get("loc", ())), "msg": err.get("msg"), "type": err.get("type")}
            for err in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """Log the details, never send them to the client."""
        request_id = getattr(request.state, "request_id", None)
        logger.error("Unhandled exception", exc_info=exc)
        return JSONResponse(
            status_code=500, content={"detail": "Internal server error", "request_id": request_id}
        )

    return app


app = create_app()


if __name__ == "__main__":
    settings = Config()
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        log_level=settings.log_level.lower(),
        reload=settings.api_debug,
    )
