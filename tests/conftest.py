
import pytest
import os
import sys
from pathlib import Path

# Add src to python path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.config import Config
from src.models.fraud_detector import FraudDetector
from src.api.main import create_app
from fastapi.testclient import TestClient

@pytest.fixture
def test_config():
    """Create a test configuration."""
    config = Config()
    config.model_name = "test_model"
    config.model_version = "v0.0.1"
    config.api_debug = True
    return config

@pytest.fixture
def mock_fraud_detector(test_config):
    """Create a mock fraud detector."""
    detector = FraudDetector(test_config)
    detector.is_trained = True
    return detector

@pytest.fixture
def client(mock_fraud_detector):
    """Create a test client with mocked dependencies."""
    # Import here to avoid circular imports or early init
    from src.api.main import app, get_fraud_detector
    
    app.dependency_overrides[get_fraud_detector] = lambda: mock_fraud_detector
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
