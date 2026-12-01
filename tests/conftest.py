import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# Make the project root importable
sys.path.append(str(Path(__file__).parent.parent))

from src.api import dependencies
from src.api.main import app
from src.models.fraud_detector import FraudDetector
from src.utils.config import Config


def make_synthetic_data(n_rows: int = 3000, fraud_rate: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Small dataset with the real column layout; fraud is driven by V1/V2."""
    rng = np.random.default_rng(seed)
    config = Config()
    df = pd.DataFrame(rng.normal(size=(n_rows, len(config.feature_columns))),
                      columns=config.feature_columns)
    df["Amount"] = rng.exponential(100, n_rows)
    is_fraud = rng.random(n_rows) < fraud_rate
    df.loc[is_fraud, "V1"] += 4
    df.loc[is_fraud, "V2"] -= 4
    df[config.target_column] = is_fraud.astype(int)
    return df


@pytest.fixture
def test_config(monkeypatch):
    """A configuration isolated from the developer's environment."""
    monkeypatch.delenv("FRAUD_THRESHOLD", raising=False)
    config = Config()
    config.model_name = "test_model"
    config.model_version = "v0.0.1"
    config.api_debug = True
    config.enable_auth = False
    config.api_key = "test-api-key"
    config.fraud_threshold = None
    return config


@pytest.fixture
def mock_fraud_detector(test_config):
    """An untrained detector that only claims to be trained."""
    detector = FraudDetector(test_config)
    detector.is_trained = True
    return detector


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic_data()


@pytest.fixture
def trained_detector(test_config, synthetic_df):
    """A real (tiny) model trained on synthetic data - no CSV needed."""
    detector = FraudDetector(test_config)
    detector.train(synthetic_df)
    return detector


@pytest.fixture
def sample_transaction(test_config):
    return {col: 0.0 for col in test_config.feature_columns}


def _client_for(detector, config):
    app.dependency_overrides[dependencies.get_fraud_detector] = lambda: detector
    app.dependency_overrides[dependencies.get_config] = lambda: config
    return TestClient(app)


@pytest.fixture
def client(mock_fraud_detector, test_config):
    """Test client backed by the mock detector (auth disabled)."""
    with _client_for(mock_fraud_detector, test_config) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def trained_client(trained_detector, test_config):
    """Test client backed by a real trained detector (auth disabled)."""
    with _client_for(trained_detector, test_config) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def auth_client(trained_detector, test_config):
    """Test client with API-key auth enabled (key: test-api-key)."""
    test_config.enable_auth = True
    with _client_for(trained_detector, test_config) as c:
        yield c
    app.dependency_overrides.clear()
