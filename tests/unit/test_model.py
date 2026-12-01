import json

import numpy as np
import pandas as pd
import pytest

from src.models.fraud_detector import DEFAULT_FRAUD_THRESHOLD, FraudDetector


def test_fraud_detector_initialization(test_config):
    detector = FraudDetector(test_config)
    assert detector.config == test_config
    assert not detector.is_trained
    assert detector.threshold == DEFAULT_FRAUD_THRESHOLD


def test_prepare_features(mock_fraud_detector):
    data = {col: np.random.rand(5) for col in mock_fraud_detector.config.feature_columns}
    X, y = mock_fraud_detector.prepare_features(pd.DataFrame(data))
    assert X.shape == (5, 30)
    assert y is None


def test_prediction_without_training(test_config):
    detector = FraudDetector(test_config)
    with pytest.raises(ValueError, match="Model must be trained"):
        detector.predict(pd.DataFrame({"col": [1]}))


def test_predict_applies_threshold(trained_detector, synthetic_df):
    trained_detector.threshold = 0.3
    result = trained_detector.predict(synthetic_df.head(50))
    probs = np.array(result["probabilities"])
    assert result["threshold"] == 0.3
    assert result["predictions"] == (probs >= 0.3).astype(int).tolist()


# --- Saving / loading ------------------------------------------------------

def test_metadata_contains_no_secrets(trained_detector, tmp_path):
    trained_detector.save_model(tmp_path)
    text = (tmp_path / "metadata_v0.0.1.json").read_text()
    for secret_field in ("api_key", "db_password", "database_url", "aws_secret_access_key", "base_dir"):
        assert secret_field not in text
    assert "test-api-key" not in text


def test_save_load_round_trip_keeps_threshold(trained_detector, test_config, tmp_path):
    trained_detector.threshold = 0.42
    trained_detector.save_model(tmp_path)

    loaded = FraudDetector(test_config)
    loaded.load_model(tmp_path)
    assert loaded.is_trained
    assert loaded.threshold == 0.42
    assert loaded.feature_names == trained_detector.feature_names


def test_env_threshold_overrides_model_metadata(trained_detector, test_config, tmp_path):
    trained_detector.threshold = 0.42
    trained_detector.save_model(tmp_path)

    test_config.fraud_threshold = 0.9
    loaded = FraudDetector(test_config)
    loaded.load_model(tmp_path)
    assert loaded.threshold == 0.9


def test_legacy_metadata_threshold_is_used(trained_detector, test_config, tmp_path):
    trained_detector.save_model(tmp_path)
    path = tmp_path / "metadata_v0.0.1.json"
    metadata = json.loads(path.read_text())
    del metadata["fraud_threshold"]
    metadata["config"] = {"fraud_threshold": 0.7}
    path.write_text(json.dumps(metadata))

    loaded = FraudDetector(test_config)
    loaded.load_model(tmp_path)
    assert loaded.threshold == 0.7


def test_unreadable_explainer_is_rebuilt(trained_detector, test_config, tmp_path, synthetic_df):
    """Old pickled explainers fail to load on newer shap; the model must still load."""
    trained_detector.save_model(tmp_path)
    (tmp_path / "explainer_v0.0.1.joblib").write_bytes(b"not a pickle")

    loaded = FraudDetector(test_config)
    loaded.load_model(tmp_path)
    assert loaded.is_trained
    assert loaded.explainer is not None
    assert len(loaded.explain_prediction(synthetic_df.head(1))) == 1
