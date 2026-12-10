"""Headless UI tests of the Streamlit app with Streamlit's AppTest (API responses are canned)."""

from pathlib import Path

import pytest

from dashboard.client import FraudAPI

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[2] / "dashboard" / "app.py")

EXPLAIN = {
    "prediction_id": "p1",
    "prediction": {
        "prediction_id": "p1",
        "is_fraud": True,
        "fraud_probability": 0.93,
        "threshold_used": 0.19,
        "model_version": "v2.1",
    },
    "explanation": {
        "expected_value": -2.0,
        "feature_names": ["V14", "V4", "Amount"],
        "shap_values": [3.0, 1.5, 0.2],
    },
    "top_features": [],
}
QUEUE = [
    {
        "prediction_id": "p1",
        "created_at": "2026-12-10T10:00:00+00:00",
        "fraud_probability": 0.93,
        "transaction": {"Amount": 1.0, "V14": -9.0},
        "model_version": "v2.1",
        "source": "single",
        "feedback": None,
    }
]
HEALTH = {
    "model": {"model_version": "v2.1", "threshold": 0.19},
    "api": {"total_predictions": 1234, "fraud_rate": 0.012, "avg_request_scoring_time_seconds": 0.004},
    "drift": {
        "enabled": True,
        "reported": True,
        "window_samples": 500,
        "score_psi": 0.05,
        "top_feature_psi": {"V14": 0.31, "V4": 0.12, "V1": 0.02},
    },
    "training": {"test": {"pr_auc": 0.879, "precision": 0.902, "recall": 0.838}},
}
STATS = {
    "predictions": 50,
    "overall": {
        "labelled": 4,
        "confusion_matrix": {"tp": 2, "fp": 1, "fn": 1, "tn": 0},
        "precision": 0.667,
        "recall": 0.667,
    },
    "by_model_version": {
        "v2.1": {
            "labelled": 4,
            "confusion_matrix": {"tp": 2, "fp": 1, "fn": 1, "tn": 0},
            "precision": 0.667,
            "recall": 0.667,
        }
    },
}
MODELS = {
    "serving": "v2.1",
    "registry_active": "v2.1",
    "reload_interval_seconds": 30,
    "versions": [
        {
            "version": "v2.1",
            "test_metrics": {"pr_auc": 0.879},
            "threshold": 0.19,
            "calibration": "platt",
            "modified": "2026-12-01T00:00:00+00:00",
        }
    ],
    "events": [{"time": "2026-12-10T15:30:12", "action": "activate", "version": "v2.1"}],
}


@pytest.fixture
def canned_api(monkeypatch):
    calls = []
    monkeypatch.setattr(FraudAPI, "ready", lambda self: {"ready": True, "model_version": "v2.1"})
    monkeypatch.setattr(FraudAPI, "explain", lambda self, tx, num_features=10: EXPLAIN)
    monkeypatch.setattr(FraudAPI, "review_queue", lambda self, *a, **k: QUEUE)
    monkeypatch.setattr(FraudAPI, "health_metrics", lambda self: HEALTH)
    monkeypatch.setattr(FraudAPI, "feedback_stats", lambda self: STATS)
    monkeypatch.setattr(FraudAPI, "models", lambda self: MODELS)
    monkeypatch.setattr(FraudAPI, "feedback", lambda self, *a, **k: calls.append(("feedback", a)) or {})
    return calls


def run_app(monkeypatch, admin_key=""):
    monkeypatch.setenv("FRAUD_API_URL", "http://example.invalid")
    monkeypatch.setenv("FRAUD_ADMIN_KEY", admin_key)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_all_tabs_render(monkeypatch, canned_api):
    at = run_app(monkeypatch)
    assert [t.label for t in at.tabs] == ["Score", "Review queue", "Monitoring"]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Scored"] == "1,234"
    assert metrics["Flag rate"] == "1.20%"
    assert metrics["Precision (reviewed)"] == "66.7%"


def test_models_tab_only_with_admin_key(monkeypatch, canned_api):
    at = run_app(monkeypatch, admin_key="secret")
    assert [t.label for t in at.tabs][-1] == "Models"


def test_score_and_give_feedback(monkeypatch, canned_api):
    at = run_app(monkeypatch)
    next(b for b in at.button if b.label == "Score and explain").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Fraud probability"] == "93.0%"
    assert "Flagged as fraud" in at.error[0].value
    next(b for b in at.button if b.label == "It was fraud").click().run()
    assert ("feedback", ("p1", True, "analyst")) in canned_api


def test_unreachable_api_shows_error(monkeypatch):
    def refuse(self):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(FraudAPI, "ready", refuse)
    at = run_app(monkeypatch)
    assert "Cannot reach the API" in at.error[0].value
    assert not at.tabs  # stopped before rendering the app


def test_review_verdict_is_saved_and_confirmed(monkeypatch, canned_api):
    at = run_app(monkeypatch)
    next(b for b in at.button if b.label == "Confirm fraud").click().run()
    assert ("feedback", ("p1", True, "analyst", "")) in canned_api
    assert any("marked as fraud" in s.value for s in at.success)
