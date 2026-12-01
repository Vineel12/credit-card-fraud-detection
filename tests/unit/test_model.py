
import pytest
import pandas as pd
import numpy as np
from src.models.fraud_detector import FraudDetector

def test_fraud_detector_initialization(test_config):
    """Test initialization of FraudDetector."""
    detector = FraudDetector(test_config)
    assert detector.config == test_config
    assert not detector.is_trained

def test_prepare_features(mock_fraud_detector):
    """Test feature preparation."""
    # Create dummy dataframe matching feature columns
    data = {col: np.random.rand(5) for col in mock_fraud_detector.config.feature_columns}
    df = pd.DataFrame(data)
    
    X, y = mock_fraud_detector.prepare_features(df)
    
    assert X.shape == (5, 30)
    assert y is None

def test_prediction_without_training(test_config):
    """Test that prediction raises error if not trained."""
    detector = FraudDetector(test_config)
    df = pd.DataFrame({'col': [1]})
    
    with pytest.raises(ValueError, match="Model must be trained"):
        detector.predict(df)
