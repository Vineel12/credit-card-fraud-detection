"""FastAPI application for fraud detection service."""

import logging
import time
from contextlib import asynccontextmanager
from typing import Dict, Any
import uvicorn
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
import pandas as pd

from .routes.health import router as health_router
from .routes.prediction import router as prediction_router
from .routes.metrics import router as metrics_router
from .middleware.logging import LoggingMiddleware
from .middleware.security import SecurityMiddleware
from .middleware.monitoring import MonitoringMiddleware
from .dependencies import set_fraud_detector, set_config, get_fraud_detector, get_config
from ..models.fraud_detector import FraudDetector
from ..utils.config import Config, setup_logging


# Global variables
fraud_detector: FraudDetector = None
config: Config = None
logger: logging.Logger = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global fraud_detector, config, logger
    
    # Startup
    config = Config()
    logger = setup_logging(config)
    logger.info("Starting Fraud Detection API...")
    
    # Set global dependencies
    set_config(config)
    
    # Initialize fraud detector
    fraud_detector = FraudDetector(config)
    set_fraud_detector(fraud_detector)
    
    # Try to load existing model
    try:
        fraud_detector.load_model()
        logger.info("Pre-trained model loaded successfully")
    except FileNotFoundError:
        logger.warning("No pre-trained model found. Model needs to be trained.")
    except Exception as e:
        logger.error(f"Error loading model: {e}")
    
    logger.info("Fraud Detection API started successfully")
    yield
    
    # Shutdown
    logger.info("Shutting down Fraud Detection API...")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="Fraud Detection API",
        description="Advanced ML-powered fraud detection system with real-time predictions and explainability",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan
    )
    
    # Add middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["*"]  # Configure appropriately for production
    )
    
    # Custom middleware
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(SecurityMiddleware)
    app.add_middleware(MonitoringMiddleware)
    
    # Include routers
    app.include_router(health_router, prefix="/health", tags=["Health"])
    app.include_router(prediction_router, prefix="/api/v1", tags=["Prediction"])
    app.include_router(metrics_router, prefix="/metrics", tags=["Metrics"])
    
    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Global exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "error": str(exc)}
        )
    
    return app


def get_fraud_detector() -> FraudDetector:
    """Dependency to get fraud detector instance."""
    from .dependencies import get_fraud_detector as _get_fraud_detector
    return _get_fraud_detector()


def get_config() -> Config:
    """Dependency to get configuration."""
    from .dependencies import get_config as _get_config
    return _get_config()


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
        reload=config.api_debug
    )