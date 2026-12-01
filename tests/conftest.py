"""Shared test fixtures.

Tests never need the 150 MB dataset: a tiny model is trained on synthetic
data and saved to a temp folder, and the real app is started against it.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.models.fraud_detector import FraudDetector
from src.utils.config import RAW_FEATURE_COLUMNS, Config

TEST_API_KEY = "test-api-key"
TEST_VERSION = "v0.0.1"


def make_synthetic_data(n_rows: int = 3000, fraud_rate: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Small dataset with the real column layout; fraud is driven by V1/V2."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n_rows, len(RAW_FEATURE_COLUMNS))), columns=RAW_FEATURE_COLUMNS)
    df["Time"] = np.sort(rng.uniform(0, 172_800, n_rows))
    df["Amount"] = rng.exponential(100, n_rows)
    is_fraud = rng.random(n_rows) < fraud_rate
    df.loc[is_fraud, "V1"] += 4
    df.loc[is_fraud, "V2"] -= 4
    df["Class"] = is_fraud.astype(int)
    return df


@pytest.fixture
def test_config(tmp_path, monkeypatch) -> Config:
    """Settings isolated from the developer's environment and .env file."""
    for var in (
        "FRAUD_THRESHOLD",
        "ENABLE_AUTH",
        "API_KEY",
        "MODEL_VERSION",
        "CORS_ORIGINS",
        "ALLOWED_HOSTS",
    ):
        monkeypatch.delenv(var, raising=False)
    return Config(
        _env_file=None,
        model_name="test_model",
        model_version=TEST_VERSION,
        models_dir=tmp_path / "models",
        logs_dir=tmp_path / "logs",
        data_dir=tmp_path / "data",
        log_format="text",
        drift_window_size=500,
        drift_min_samples=50,
        enable_auth=False,
        api_key=TEST_API_KEY,
    )


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return make_synthetic_data()


@pytest.fixture(scope="session")
def _session_trained(synthetic_df, tmp_path_factory) -> FraudDetector:
    """Train once per test session (keeps the suite fast)."""
    config = Config(
        _env_file=None, model_version=TEST_VERSION, models_dir=tmp_path_factory.mktemp("session_models")
    )
    detector = FraudDetector(config)
    detector.train(synthetic_df, xgb_params={"n_estimators": 200})
    return detector


@pytest.fixture
def trained_detector(_session_trained, test_config) -> FraudDetector:
    """A freshly loaded copy of the session model, bound to this test's config."""
    _session_trained.save_model(test_config.models_dir)
    detector = FraudDetector(test_config)
    detector.load_model()
    detector.training_metrics = _session_trained.training_metrics
    return detector


@pytest.fixture
def untrained_detector(test_config) -> FraudDetector:
    return FraudDetector(test_config)


@pytest.fixture
def sample_transaction() -> dict:
    return {col: 0.0 for col in RAW_FEATURE_COLUMNS}


@pytest.fixture
def make_client(test_config, _session_trained):
    """Factory: start the real app with the given settings changes.

    with_model=False starts it with an empty models folder.
    """
    clients = []

    def _make(with_model: bool = True, **overrides) -> TestClient:
        for key, value in overrides.items():
            setattr(test_config, key, value)
        if with_model:
            _session_trained.save_model(test_config.models_dir)
        client = TestClient(create_app(test_config))
        client.__enter__()
        clients.append(client)
        return client

    yield _make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client) -> TestClient:
    """App with the trained test model and auth disabled."""
    return make_client()


@pytest.fixture
def auth_client(make_client) -> TestClient:
    """App with API-key auth enabled (key: TEST_API_KEY)."""
    return make_client(enable_auth=True)


@pytest.fixture
def no_model_client(make_client) -> TestClient:
    """App started without any model files."""
    return make_client(with_model=False)
