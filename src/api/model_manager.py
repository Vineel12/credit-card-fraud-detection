"""Loading, switching and hot-reloading the served model.

The serving detector lives on `app.state.detector`. Switching versions loads
the new model completely first, then swaps the reference in one assignment:
requests already running finish on the old model, new requests get the new
one, and a version that fails to load never replaces a working model.
"""

import logging
import threading
from typing import Any, Dict

from fastapi import FastAPI

from ..models.fraud_detector import FraudDetector
from ..models.registry import ModelRegistry
from ..monitoring.drift import DriftMonitor
from ..utils.config import Config

logger = logging.getLogger(__name__)


class ModelManager:
    def __init__(self, app: FastAPI, config: Config):
        self.app = app
        self.config = config
        self.registry = ModelRegistry(config.models_dir)
        self._lock = threading.Lock()

    @property
    def serving_version(self) -> str | None:
        detector: FraudDetector | None = getattr(self.app.state, "detector", None)
        return detector.model_version if detector is not None and detector.is_trained else None

    def load(self, version: str) -> FraudDetector:
        """Load a version completely (raises if it can't be loaded)."""
        detector = FraudDetector(self.config.model_copy(update={"model_version": version}))
        detector.load_model()
        return detector

    def _install(self, detector: FraudDetector) -> None:
        drift = None
        if detector.is_trained and detector.drift_reference:
            drift = DriftMonitor(detector.drift_reference, self.config.drift_window_size)
        elif detector.is_trained:
            logger.warning(
                "Model has no drift reference; drift monitoring is off",
                extra={"version": detector.model_version},
            )
        # Two plain assignments: each request reads app.state.detector once.
        self.app.state.drift_monitor = drift
        self.app.state.detector = detector

    def startup(self) -> None:
        """Serve the registry's active version, or MODEL_VERSION when there is no registry."""
        version: str = self.registry.active_version() or self.config.model_version
        source = "registry" if self.registry.path.exists() else "MODEL_VERSION"
        try:
            detector = self.load(version)
            logger.info("Model loaded", extra={"version": version, "source": source})
        except FileNotFoundError:
            logger.warning(
                "No trained model found - run `python -m src.train`. /health/ready will report 503.",
                extra={"version": version, "source": source},
            )
            detector = FraudDetector(self.config.model_copy(update={"model_version": version}))
        except Exception:
            logger.exception("Error loading model", extra={"version": version})
            detector = FraudDetector(self.config.model_copy(update={"model_version": version}))
        self._install(detector)

    def activate(self, version: str, by: str, reason: str | None = None) -> FraudDetector:
        """Load `version`, record it as active in the registry, and start serving it."""
        with self._lock:
            detector = self.load(version)  # fails before anything changes
            self.registry.set_active(version, by=by, reason=reason)
            self._install(detector)
        logger.info("Model activated", extra={"version": version, "by": by, "reason": reason})
        return detector

    def sync_with_registry(self) -> bool:
        """Switch to the registry's active version if it changed. Returns True if it did."""
        active = self.registry.active_version()
        if not active or active == self.serving_version:
            return False
        with self._lock:
            if active == self.serving_version:  # another thread already switched
                return False
            try:
                detector = self.load(active)
            except Exception:
                logger.exception(
                    "Registry names a version that can't be loaded; keeping the current model",
                    extra={"version": active},
                )
                return False
            previous = self.serving_version
            self._install(detector)
        logger.info("Model hot-reloaded from registry", extra={"version": active, "previous": previous})
        return True

    def status(self, events: int = 20) -> Dict[str, Any]:
        state = self.registry.read()
        return {
            "serving": self.serving_version,
            "registry_active": state["active"],
            "reload_interval_seconds": self.config.model_reload_interval,
            "versions": self.registry.available_versions(),
            "events": state["events"][-events:],
        }
