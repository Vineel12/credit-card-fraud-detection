import math

import numpy as np
import pandas as pd
import pytest

from dashboard.charts import psi_chart, review_table, sigmoid, waterfall_frame
from dashboard.client import APIError, FraudAPI

ADMIN_KEY = "dash-admin-key"


def api_for(test_client, admin_key=""):
    """The dashboard client, sending its requests into the real app (no network)."""
    return FraudAPI("http://testserver", admin_key=admin_key, http=test_client)


def test_score_and_explain(client, sample_transaction):
    api = api_for(client)
    assert api.ready()["ready"] is True
    result = api.explain({**sample_transaction, "V1": 4.0, "V2": -4.0}, num_features=5)
    assert result["prediction"]["is_fraud"] is True
    assert len(result["top_features"]) == 5


def test_review_and_feedback(client, sample_transaction):
    api = api_for(client)
    batch = api.predict_batch([{**sample_transaction, "V1": 4.0, "V2": -4.0}, sample_transaction])
    queue = api.review_queue(limit=10)
    assert [p["prediction_id"] for p in queue] == [batch["predictions"][0]["prediction_id"]]
    api.feedback(queue[0]["prediction_id"], True, analyst="ana", note="")
    assert api.review_queue(limit=10) == []
    assert api.feedback_stats()["overall"]["confusion_matrix"]["tp"] == 1


def test_errors_become_api_errors(client):
    api = api_for(client)
    with pytest.raises(APIError, match="404"):
        api.feedback("unknown", True)
    with pytest.raises(APIError, match="403"):
        api.models()  # admin endpoints are disabled without ADMIN_API_KEY
    with pytest.raises(APIError, match="Cannot reach"):
        FraudAPI("http://127.0.0.1:9", timeout=1).feedback_stats()


def test_admin_models(make_client):
    api = api_for(make_client(admin_api_key=ADMIN_KEY), admin_key=ADMIN_KEY)
    assert api.has_admin
    assert api.models()["serving"] == "v0.0.1"


def test_health_metrics(client, sample_transaction):
    api = api_for(client)
    api.predict_batch([sample_transaction] * 3)
    assert api.health_metrics()["api"]["total_predictions"] >= 3


# --- charts -------------------------------------------------------------------


def test_waterfall_adds_up_to_the_raw_model_score(client, trained_detector, sample_transaction):
    tx = {**sample_transaction, "V1": 3.0, "V2": -2.0, "Amount": 12.0}
    result = api_for(client).explain(tx)
    frame = waterfall_frame(result["explanation"], tx, top_n=4)

    assert list(frame["label"][:1]) == ["baseline"] and frame["label"].iloc[-1] == "model score"
    assert len(frame) == 1 + 4 + 1 + 1  # baseline, top 4, "other features", score
    expected_end = result["explanation"]["expected_value"] + sum(result["explanation"]["shap_values"])
    assert frame["end"].iloc[-1] == pytest.approx(expected_end)
    raw = trained_detector.model.predict_proba(trained_detector.prepare_features(pd.DataFrame([tx])))[0, 1]
    assert sigmoid(frame["end"].iloc[-1]) == pytest.approx(raw, rel=1e-4)
    # every step starts where the previous one ended
    steps = frame.iloc[1:-1]
    assert np.allclose(steps["start"].to_numpy()[1:], steps["end"].to_numpy()[:-1])


def test_waterfall_without_remainder():
    explanation = {"expected_value": -1.0, "feature_names": ["a", "b"], "shap_values": [0.5, -0.25]}
    frame = waterfall_frame(explanation, {"a": 1.0, "b": 2.0}, top_n=5)
    assert list(frame["label"]) == ["baseline", "a = 1.00", "b = 2.00", "model score"]
    assert frame["end"].iloc[-1] == pytest.approx(-0.75)
    assert list(frame["kind"]) == ["total", "towards fraud", "towards legitimate", "total"]


def test_psi_chart_and_review_table():
    spec = psi_chart({"V1": 0.05, "V2": 0.15, "V3": 0.4}).to_dict()
    assert spec["layer"][0]["mark"]["type"] == "bar"
    statuses = {r["feature"]: r["status"] for r in spec["datasets"][next(iter(spec["datasets"]))]}
    assert statuses == {"V1": "stable", "V2": "watch", "V3": "drift"}

    table = review_table(
        [
            {
                "created_at": "2026-12-10T10:00:00+00:00",
                "fraud_probability": 0.91234,
                "transaction": {"Amount": 1.0},
                "model_version": "v2.1",
                "source": "single",
                "prediction_id": "abc",
            }
        ]
    )
    assert table.iloc[0].to_dict() == {
        "time (UTC)": "2026-12-10 10:00:00",
        "probability": 0.9123,
        "amount": 1.0,
        "model": "v2.1",
        "source": "single",
        "prediction_id": "abc",
    }
    assert math.isclose(sigmoid(0.0), 0.5)
