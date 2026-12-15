import sys

import pandas as pd
import pytest

from src import retrain
from src.models.fraud_detector import FraudDetector
from src.models.registry import ModelRegistry
from src.storage.prediction_store import PredictionStore
from src.utils.config import RAW_FEATURE_COLUMNS, Config
from tests.conftest import make_synthetic_data


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Base CSV, an active model v1.0 trained on it, and an empty prediction store."""
    for var in ("MODEL_VERSION", "FRAUD_THRESHOLD"):
        monkeypatch.delenv(var, raising=False)
    models = tmp_path / "models"
    data = tmp_path / "base.csv"
    make_synthetic_data(n_rows=2000, seed=1).to_csv(data, index=False)
    config = Config(_env_file=None, model_version="v1.0", models_dir=models)
    detector = FraudDetector(config)
    detector.train(pd.read_csv(data), xgb_params={"n_estimators": 100}, calibration="platt")
    detector.save_model(models)
    ModelRegistry(models).set_active("v1.0", by="test")
    return {
        "tmp": tmp_path,
        "models": models,
        "data": data,
        "store": tmp_path / "predictions.db",
        "config": config,
    }


def add_feedback(store_path, frame):
    store = PredictionStore(store_path)
    records = []
    for i, row in enumerate(frame.to_dict("records")):
        records.append(
            {
                "prediction_id": f"p{i}",
                "source": "single",
                "model_version": "v1.0",
                "threshold": 0.5,
                "fraud_probability": 0.5,
                "is_fraud": False,
                "transaction": {c: row[c] for c in RAW_FEATURE_COLUMNS},
            }
        )
    store.save_predictions(records)
    for i, row in enumerate(frame.to_dict("records")):
        store.record_feedback(f"p{i}", is_fraud=bool(row["Class"]))
    store.close()


def run(monkeypatch, setup, *extra):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "retrain",
            "--data",
            str(setup["data"]),
            "--store",
            str(setup["store"]),
            "--models-dir",
            str(setup["models"]),
            "--report-dir",
            str(setup["tmp"] / "reports"),
            *extra,
        ],
    )
    retrain.main()


def test_skips_when_too_few_labels(monkeypatch, setup):
    add_feedback(setup["store"], make_synthetic_data(n_rows=5, seed=7))
    with pytest.raises(SystemExit, match="nothing to retrain"):
        run(monkeypatch, setup)
    events = ModelRegistry(setup["models"]).read()["events"]
    assert events[-1]["action"] == "retrain_skipped"


def test_promotes_candidate_that_is_not_worse(monkeypatch, setup):
    add_feedback(setup["store"], make_synthetic_data(n_rows=300, fraud_rate=0.2, seed=8))
    run(monkeypatch, setup)
    registry = ModelRegistry(setup["models"])
    assert registry.active_version() == "v1.1"
    assert registry.has_version("v1.1")
    report = (setup["tmp"] / "reports" / "retrain_v1.1.md").read_text()
    assert "## Decision: **promoted**" in report
    assert "60 newest held out" in report  # 20% of 300 as recent feedback


def test_rejects_candidate_below_required_gain(monkeypatch, setup):
    add_feedback(setup["store"], make_synthetic_data(n_rows=300, fraud_rate=0.2, seed=8))
    run(monkeypatch, setup, "--min-improvement", "0.5")
    registry = ModelRegistry(setup["models"])
    assert registry.active_version() == "v1.0"
    assert registry.has_version("v1.1")  # kept for inspection
    assert registry.read()["events"][-1]["action"] == "candidate_rejected"
    assert "## Decision: **rejected**" in (setup["tmp"] / "reports" / "retrain_v1.1.md").read_text()


def test_drops_labels_that_match_evaluation_rows(monkeypatch, setup):
    base = pd.read_csv(setup["data"])
    _, val_df, test_df = FraudDetector(setup["config"]).split_data(base)
    add_feedback(setup["store"], pd.concat([test_df.head(30), make_synthetic_data(n_rows=100, seed=9)]))
    run(monkeypatch, setup, "--dry-run")
    report = (setup["tmp"] / "reports" / "retrain_v1.1.md").read_text()
    assert "30 dropped because they match validation/test rows" in report


@pytest.mark.parametrize("deduplicated", [True, False])
def test_rebuilds_the_split_of_the_active_model(monkeypatch, setup, deduplicated):
    """With repeated rows in the data, the active model's own duplicate handling is used."""
    base = pd.read_csv(setup["data"])
    base = pd.concat([base, base.head(400)], ignore_index=True)
    base.to_csv(setup["data"], index=False)
    detector = FraudDetector(setup["config"])
    detector.train(base, xgb_params={"n_estimators": 50}, calibration="platt", deduplicate=deduplicated)
    detector.save_model(setup["models"])
    add_feedback(setup["store"], make_synthetic_data(n_rows=100, fraud_rate=0.2, seed=8))
    run(monkeypatch, setup)

    candidate = FraudDetector(setup["config"].model_copy(update={"model_version": "v1.1"}))
    candidate.load_model()
    active_metrics, metrics = detector.training_metrics, candidate.training_metrics
    assert metrics["deduplicated"] is deduplicated
    assert metrics["split_sizes"]["test"] == active_metrics["split_sizes"]["test"]
    assert metrics["test"]["n_fraud"] == active_metrics["test"]["n_fraud"]


def test_dry_run_changes_nothing(monkeypatch, setup):
    add_feedback(setup["store"], make_synthetic_data(n_rows=100, seed=10))
    run(monkeypatch, setup, "--dry-run")
    registry = ModelRegistry(setup["models"])
    assert registry.active_version() == "v1.0"
    assert not registry.has_version("v1.1")
    assert "would " in (setup["tmp"] / "reports" / "retrain_v1.1.md").read_text()


def test_next_version(tmp_path):
    (tmp_path / "model_v2.2.json").write_text("{}")
    assert retrain.next_version("v2.1", tmp_path) == "v2.3"
    assert retrain.next_version("custom", tmp_path) == "v2.1"


def test_decision_rule():
    def m(pr):
        return {"pr_auc": pr}

    assert retrain.decide({"test": m(0.8), "recent": None}, {"test": m(0.81), "recent": None}, 0.0)[0] is True
    assert (
        retrain.decide({"test": m(0.8), "recent": None}, {"test": m(0.79), "recent": None}, 0.0)[0] is False
    )
    worse_recently = retrain.decide(
        {"test": m(0.8), "recent": m(0.9)}, {"test": m(0.85), "recent": m(0.7)}, 0.0
    )
    assert worse_recently[0] is False and any("recent" in r for r in worse_recently[1])
