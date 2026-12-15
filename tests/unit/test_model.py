import json

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

from src.models.evaluation import choose_threshold, evaluate
from src.models.features import DEFAULT_FEATURES, LEGACY_FEATURES
from src.models.fraud_detector import DEFAULT_FRAUD_THRESHOLD, FraudDetector


def test_fraud_detector_initialization(test_config):
    detector = FraudDetector(test_config)
    assert detector.config == test_config
    assert not detector.is_trained
    assert detector.threshold == DEFAULT_FRAUD_THRESHOLD


def test_prepare_features_uses_default_features(untrained_detector):
    data = {col: np.random.rand(5) for col in untrained_detector.config.feature_columns}
    X = untrained_detector.prepare_features(pd.DataFrame(data))
    assert X.shape == (5, len(DEFAULT_FEATURES))
    assert "Time" not in DEFAULT_FEATURES


def test_prepare_features_never_fits_or_mutates(trained_detector, synthetic_df):
    names_before = list(trained_detector.feature_names)
    trained_detector.prepare_features(synthetic_df.head(1))
    assert trained_detector.feature_names == names_before
    assert trained_detector.scaler is None


# --- Training --------------------------------------------------------------


def test_split_is_stratified_and_disjoint(test_config, synthetic_df):
    train, val, test = FraudDetector(test_config).split_data(synthetic_df)
    assert len(train) + len(val) + len(test) == len(synthetic_df)
    assert not (
        set(train.index) & set(val.index)
        or set(train.index) & set(test.index)
        or set(val.index) & set(test.index)
    )
    overall = synthetic_df["Class"].mean()
    for part in (train, val, test):
        assert abs(part["Class"].mean() - overall) < 0.01


def test_training_reports_validation_and_test(trained_detector):
    metrics = trained_detector.training_metrics
    for split in ("validation", "test"):
        assert {"pr_auc", "roc_auc", "precision", "recall", "confusion_matrix"} <= metrics[split].keys()
    # threshold is chosen on validation and stored on the detector
    assert metrics["validation"]["threshold"] == trained_detector.threshold
    # The synthetic data is separable after one tree on some platforms, so 0 is valid
    assert isinstance(metrics["best_iteration"], int) and metrics["best_iteration"] >= 0
    assert metrics["test"]["pr_auc"] > 0.9  # synthetic data is easy to separate


def test_choose_threshold_f1_and_cost():
    # one legitimate transaction (0.8) scores between the two frauds (0.7, 0.9)
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.7, 0.9])
    assert choose_threshold(y, p, "f1") == pytest.approx(0.7)
    # missed fraud expensive -> catch both frauds and accept the false alarm
    assert choose_threshold(y, p, "cost", cost_fn=100, cost_fp=1) == pytest.approx(0.7)
    # false alarm expensive -> be stricter and only flag the 0.9 fraud
    assert choose_threshold(y, p, "cost", cost_fn=1, cost_fp=100) == pytest.approx(0.9)
    with pytest.raises(ValueError):
        choose_threshold(y, p, "magic")


def test_evaluate_confusion_matrix():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.8, 0.9, 0.2])
    m = evaluate(y, p, threshold=0.5, cost_fn=10, cost_fp=1)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["cost"] == 11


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


def test_saved_model_is_native_json_without_pickles(trained_detector, tmp_path):
    trained_detector.save_model(tmp_path)
    assert (tmp_path / "model_v0.0.1.json").exists()
    assert not list(tmp_path.glob("*.joblib"))


def test_loaded_model_gives_identical_predictions(trained_detector, test_config, tmp_path, synthetic_df):
    trained_detector.save_model(tmp_path)
    loaded = FraudDetector(test_config)
    loaded.load_model(tmp_path)
    before = trained_detector.predict(synthetic_df.head(20))
    after = loaded.predict(synthetic_df.head(20))
    assert np.allclose(before["probabilities"], after["probabilities"])
    assert before["predictions"] == after["predictions"]


def test_explanation_includes_feature_values(trained_detector, synthetic_df):
    row = synthetic_df.head(1)
    top = trained_detector.explain_prediction(row, num_features=3)[0]["top_features"]
    assert len(top) == 3
    for item in top:
        assert item["value"] == pytest.approx(float(row[item["feature"]].iloc[0]))
    shap_abs = [abs(item["shap_value"]) for item in top]
    assert shap_abs == sorted(shap_abs, reverse=True)


def test_legacy_v1_model_still_loads(test_config, tmp_path, synthetic_df):
    """v1.0 = pickled XGBoost model + StandardScaler + (possibly unreadable) explainer."""
    X = synthetic_df[LEGACY_FEATURES]
    scaler = StandardScaler().fit(X)
    model = xgb.XGBClassifier(n_estimators=20).fit(scaler.transform(X), synthetic_df["Class"])
    joblib.dump(model, tmp_path / "model_v0.0.1.joblib")
    joblib.dump(scaler, tmp_path / "scaler_v0.0.1.joblib")
    (tmp_path / "explainer_v0.0.1.joblib").write_bytes(b"not a pickle")
    (tmp_path / "metadata_v0.0.1.json").write_text(
        json.dumps({"feature_names": LEGACY_FEATURES, "fraud_threshold": 0.8})
    )

    loaded = FraudDetector(test_config)
    loaded.load_model(tmp_path)
    assert loaded.is_trained and loaded.threshold == 0.8
    assert loaded.feature_names == LEGACY_FEATURES
    expected = model.predict_proba(scaler.transform(X.head(10)))[:, 1]
    assert np.allclose(loaded.predict(synthetic_df.head(10))["probabilities"], expected)
    assert loaded.explainer is not None
    assert len(loaded.explain_prediction(synthetic_df.head(1))) == 1


def test_missing_model_raises(test_config, tmp_path):
    with pytest.raises(FileNotFoundError):
        FraudDetector(test_config).load_model(tmp_path)


def test_time_split_is_chronological(test_config, synthetic_df):
    train, val, test = FraudDetector(test_config).split_data(synthetic_df, "time")
    assert len(train) + len(val) + len(test) == len(synthetic_df)
    assert train["Time"].max() <= val["Time"].min()
    assert val["Time"].max() <= test["Time"].min()
    assert len(train) == int(len(synthetic_df) * 0.6)


@pytest.mark.parametrize("strategy", ["random", "time"])
def test_deduplicated_split_has_no_twins(test_config, synthetic_df, strategy):
    # Same transactions again at another time: twins to the model, which never sees Time
    repeats = synthetic_df.head(200).assign(Time=synthetic_df["Time"].max() + 1)
    df = pd.concat([synthetic_df, repeats], ignore_index=True)
    train, val, test = FraudDetector(test_config).split_data(df, strategy, deduplicate=True)
    combined = pd.concat([train, val, test])
    assert len(combined) == len(synthetic_df)
    assert not combined.duplicated(DEFAULT_FEATURES).any()
    assert combined["Time"].max() == synthetic_df["Time"].max()  # the first copy is kept


def test_duplicates_are_kept_by_default(test_config, synthetic_df):
    df = pd.concat([synthetic_df, synthetic_df.head(50)], ignore_index=True)
    assert sum(map(len, FraudDetector(test_config).split_data(df))) == len(df)


def test_unknown_split_strategy_raises(test_config, synthetic_df):
    with pytest.raises(ValueError, match="split strategy"):
        FraudDetector(test_config).split_data(synthetic_df, "magic")


def test_training_with_time_split(test_config, synthetic_df):
    metrics = FraudDetector(test_config).train(synthetic_df, xgb_params={"n_estimators": 50}, split="time")
    assert metrics["split_strategy"] == "time"
