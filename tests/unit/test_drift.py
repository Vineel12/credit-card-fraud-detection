import json

import numpy as np
import pytest

from src.models.fraud_detector import FraudDetector
from src.monitoring.drift import DriftMonitor, build_reference, psi


@pytest.fixture
def reference():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(5000, 2))
    scores = rng.beta(0.5, 20, size=5000)
    return build_reference(features, ["a", "b"], scores)


def test_psi_identical_is_zero():
    assert psi([0.25, 0.25, 0.5], [0.25, 0.25, 0.5]) == pytest.approx(0.0)


def test_psi_handles_empty_bins():
    assert np.isfinite(psi([0.5, 0.5, 0.0], [0.0, 0.5, 0.5]))


def test_reference_bins_cover_all_data(reference):
    for dist in [*reference["features"].values(), reference["score"]]:
        assert sum(dist["expected"]) == pytest.approx(1.0)
        assert len(dist["expected"]) == len(dist["edges"]) + 1
    assert json.loads(json.dumps(reference)) == reference  # stored in model metadata


def test_same_distribution_is_stable(reference):
    rng = np.random.default_rng(1)
    monitor = DriftMonitor(reference, window_size=2000)
    monitor.observe(rng.normal(size=(2000, 2)), rng.beta(0.5, 20, size=2000))
    drift = monitor.compute()
    assert drift["n_samples"] == 2000
    assert max(drift["features"].values()) < 0.05
    assert drift["score"] < 0.05


def test_shifted_feature_is_detected(reference):
    rng = np.random.default_rng(2)
    rows = rng.normal(size=(1000, 2))
    rows[:, 0] += 1.5  # shift feature "a" only
    monitor = DriftMonitor(reference)
    monitor.observe(rows, rng.beta(0.5, 20, size=1000))
    drift = monitor.compute()
    assert drift["features"]["a"] > 0.2
    assert drift["features"]["b"] < 0.1


def test_window_keeps_only_recent_requests(reference):
    monitor = DriftMonitor(reference, window_size=100)
    monitor.observe(np.zeros((250, 2)), np.zeros(250))
    assert monitor.n_samples == 100


def test_empty_window(reference):
    assert DriftMonitor(reference).compute() == {"n_samples": 0, "features": {}, "score": None}


def test_training_stores_reference_in_metadata(trained_detector, test_config, tmp_path):
    ref = trained_detector.drift_reference
    assert set(ref["features"]) == set(trained_detector.feature_names)
    trained_detector.save_model(tmp_path)
    loaded = FraudDetector(test_config)
    loaded.load_model(tmp_path)
    assert loaded.drift_reference == ref
