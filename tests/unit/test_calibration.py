import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.models.calibration import apply_calibrator, calibration_summary, fit_calibrator
from src.models.fraud_detector import FraudDetector


@pytest.fixture(scope="module")
def inflated_scores():
    """True fraud probabilities, plus 'raw' scores that overstate them (like scale_pos_weight does)."""
    rng = np.random.default_rng(0)
    logit_true = rng.normal(-4, 2, size=40_000)
    p_true = 1 / (1 + np.exp(-logit_true))
    y = (rng.random(p_true.size) < p_true).astype(int)
    raw = 1 / (1 + np.exp(-(logit_true + 3)))  # shifted up by 3 log-odds
    return raw, y


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibration_improves_log_loss(inflated_scores, method):
    raw, y = inflated_scores
    calibrator = fit_calibrator(raw[:20_000], y[:20_000], method)
    before = calibration_summary(y[20_000:], raw[20_000:])
    after = calibration_summary(y[20_000:], apply_calibrator(calibrator, raw[20_000:]))
    assert after["log_loss"] < before["log_loss"]
    assert after["brier"] < before["brier"]
    # calibrated mean probability should be close to the observed fraud rate
    assert abs(after["mean_predicted"] - after["observed_rate"]) < 0.01


def test_platt_recovers_the_shift(inflated_scores):
    raw, y = inflated_scores
    calibrator = fit_calibrator(raw, y, "platt")
    assert calibrator["a"] == pytest.approx(1.0, abs=0.1)
    assert calibrator["b"] == pytest.approx(-3.0, abs=0.2)


@pytest.mark.parametrize("method", ["platt", "isotonic", "none"])
def test_calibrator_is_json_and_monotonic(inflated_scores, method):
    raw, y = inflated_scores
    calibrator = json.loads(json.dumps(fit_calibrator(raw, y, method)))  # stored in metadata
    grid = np.linspace(0.001, 0.999, 500)
    out = apply_calibrator(calibrator, grid)
    assert np.all((out >= 0) & (out <= 1))
    assert np.all(np.diff(out) >= -1e-12)  # never reverses the ranking


def test_platt_keeps_ranking_metrics(inflated_scores):
    raw, y = inflated_scores
    calibrated = apply_calibrator(fit_calibrator(raw, y, "platt"), raw)
    assert average_precision_score(y, calibrated) == pytest.approx(average_precision_score(y, raw))


def test_no_calibrator_is_identity():
    scores = np.array([0.1, 0.5, 0.9])
    assert np.array_equal(apply_calibrator(None, scores), scores)
    assert np.array_equal(apply_calibrator({"method": "none"}, scores), scores)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        fit_calibrator(np.array([0.1, 0.9]), np.array([0, 1]), "magic")
    with pytest.raises(ValueError):
        apply_calibrator({"method": "magic"}, np.array([0.5]))


def test_summary_bands_cover_all_rows():
    y = np.array([0, 0, 1, 1, 0])
    p = np.array([0.001, 0.05, 0.3, 0.9, 0.6])
    summary = calibration_summary(y, p)
    assert sum(b["n"] for b in summary["bands"]) == len(y)


def test_detector_trains_saves_and_loads_calibration(test_config, synthetic_df, tmp_path):
    detector = FraudDetector(test_config)
    metrics = detector.train(synthetic_df, xgb_params={"n_estimators": 200}, calibration="platt")
    assert detector.calibrator["method"] == "platt"
    assert metrics["calibration"]["method"] == "platt"
    assert metrics["calibration"]["test_calibrated"]["log_loss"] > 0

    # decisions use the threshold in calibrated-probability space
    result = detector.predict(synthetic_df.head(200))
    probs = np.array(result["probabilities"])
    assert result["predictions"] == (probs >= detector.threshold).astype(int).tolist()

    detector.save_model(tmp_path)
    loaded = FraudDetector(test_config)
    loaded.load_model(tmp_path)
    assert loaded.calibrator == detector.calibrator
    assert np.allclose(loaded.predict(synthetic_df.head(200))["probabilities"], probs)


def test_tuned_scale_pos_weight_from_params(test_config, synthetic_df):
    detector = FraudDetector(test_config)
    metrics = detector.train(synthetic_df, xgb_params={"n_estimators": 50, "scale_pos_weight": 7.5})
    assert metrics["scale_pos_weight"] == {"strategy": "params", "value": 7.5}
    assert detector.model.get_params()["scale_pos_weight"] == 7.5
