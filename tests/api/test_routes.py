import json
import logging

import pytest
from fastapi.testclient import TestClient

from src import __version__
from src.api.main import validate_security_config
from src.api.schemas import MAX_BATCH_SIZE
from tests.conftest import TEST_API_KEY

# --- Health ----------------------------------------------------------------


def test_health_check(client):
    response = client.get("/health/")
    assert response.status_code == 200
    assert response.json()["version"] == __version__


def test_liveness(client):
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json()["alive"] is True


def test_readiness_with_model(client):
    response = client.get("/health/ready")
    assert response.status_code == 200
    assert response.json()["model_version"] == "v0.0.1"


def test_readiness_without_model_is_503(no_model_client):
    response = no_model_client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["ready"] is False


def test_info_shows_no_secrets(client):
    response = client.get("/health/info")
    assert response.status_code == 200
    assert TEST_API_KEY not in response.text
    assert response.json()["version"] == __version__


# --- Predictions -----------------------------------------------------------


def test_predict(client, sample_transaction):
    response = client.post("/api/v1/predict", json=sample_transaction)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["is_fraud"] == (body["fraud_probability"] >= body["threshold_used"])
    assert body["model_version"] == "v0.0.1"


def test_predict_flags_obvious_fraud(client, sample_transaction):
    """The synthetic model learned that high V1 + low V2 means fraud."""
    sample_transaction.update(V1=4.0, V2=-4.0)
    assert client.post("/api/v1/predict", json=sample_transaction).json()["is_fraud"] is True


def test_predict_without_model_is_503(no_model_client, sample_transaction):
    assert no_model_client.post("/api/v1/predict", json=sample_transaction).status_code == 503


@pytest.mark.parametrize(
    "change",
    [
        {"Amount": -1},  # negative amount
        {"V1": "not a number"},  # wrong type
        {"unexpected_field": 1.0},  # typo / unknown field
    ],
)
def test_predict_validation_errors(client, sample_transaction, change):
    sample_transaction.update(change)
    assert client.post("/api/v1/predict", json=sample_transaction).status_code == 422


def test_predict_missing_field(client, sample_transaction):
    del sample_transaction["V14"]
    assert client.post("/api/v1/predict", json=sample_transaction).status_code == 422


def test_predict_rejects_nan(client, sample_transaction):
    body = json.dumps(sample_transaction).replace('"V1": 0.0', '"V1": NaN')
    response = client.post("/api/v1/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_prediction_error_does_not_leak_details(client, sample_transaction, monkeypatch):
    def boom(_df):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(client.app.state.detector, "predict", boom)
    response = client.post("/api/v1/predict", json=sample_transaction)
    assert response.status_code == 500
    assert "secret internal detail" not in response.text


def test_batch_predict(client, sample_transaction):
    fraud = {**sample_transaction, "V1": 4.0, "V2": -4.0}
    response = client.post("/api/v1/predict/batch", json={"transactions": [sample_transaction, fraud]})
    assert response.status_code == 200
    body = response.json()
    assert body["total_transactions"] == 2
    assert body["fraud_count"] == sum(p["is_fraud"] for p in body["predictions"])
    assert body["predictions"][1]["is_fraud"] is True


@pytest.mark.parametrize("size", [0, MAX_BATCH_SIZE + 1])
def test_batch_size_limits(client, sample_transaction, size):
    response = client.post("/api/v1/predict/batch", json={"transactions": [sample_transaction] * size})
    assert response.status_code == 422


def test_explain(client, sample_transaction):
    response = client.post("/api/v1/explain?num_features=3", json=sample_transaction)
    assert response.status_code == 200
    body = response.json()
    assert len(body["top_features"]) == 3
    assert len(body["explanation"]["shap_values"]) == len(body["explanation"]["feature_names"])
    importances = [f["importance"] for f in body["top_features"]]
    assert importances == sorted(importances, reverse=True)


def test_explain_rejects_bad_num_features(client, sample_transaction):
    assert client.post("/api/v1/explain?num_features=0", json=sample_transaction).status_code == 422


# --- Audit log -------------------------------------------------------------


def test_predictions_are_audited(client, test_config, sample_transaction):
    response = client.post("/api/v1/predict", json=sample_transaction)
    records = [json.loads(line) for line in test_config.resolved_audit_log_path.read_text().splitlines()]
    assert records[-1]["prediction_id"] == response.json()["prediction_id"]
    assert records[-1]["request_id"] == response.headers["X-Request-ID"]
    assert records[-1]["transaction"]["Amount"] == 0.0


def test_batch_writes_one_audit_record_per_transaction(client, test_config, sample_transaction):
    client.post("/api/v1/predict/batch", json={"transactions": [sample_transaction] * 3})
    records = test_config.resolved_audit_log_path.read_text().splitlines()
    assert len(records) == 3


def test_audit_can_be_disabled(make_client, test_config, sample_transaction):
    client = make_client(audit_log_enabled=False)
    client.post("/api/v1/predict", json=sample_transaction)
    assert not test_config.resolved_audit_log_path.exists()


# --- Metrics ---------------------------------------------------------------


def test_metrics_endpoint(client):
    response = client.get("/metrics/")
    assert response.status_code == 200
    assert "api_requests_total" in response.text
    assert 'fraud_model_info{is_trained="true",model_version="v0.0.1"} 1.0' in response.text


def test_predictions_are_counted(client, sample_transaction):
    def count():
        text = client.get("/metrics/").text
        line = next(
            ln
            for ln in text.splitlines()
            if ln.startswith('fraud_predictions_total{prediction_type="single",result="legit"}')
        )
        return float(line.split()[-1])

    before = count()
    client.post("/api/v1/predict", json=sample_transaction)
    assert count() == before + 1


def test_metrics_use_route_templates(client):
    client.get("/no/such/path/12345")
    text = client.get("/metrics/").text
    assert "/no/such/path/12345" not in text
    assert 'endpoint="unmatched"' in text
    assert 'endpoint="/health/"' in text


def test_health_metrics(client, sample_transaction):
    client.post("/api/v1/predict", json=sample_transaction)
    response = client.get("/metrics/health-metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["model"]["model_loaded"] is True
    assert body["api"]["total_predictions"] >= 1
    assert 0.0 <= body["api"]["fraud_rate"] <= 1.0


def test_metrics_can_be_disabled(make_client):
    client = make_client(enable_metrics=False)
    assert client.get("/metrics/").status_code == 404


# --- Middleware ------------------------------------------------------------


def test_security_headers(client):
    response = client.get("/health/")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert "Content-Security-Policy" in response.headers


def test_docs_page_not_blocked_by_csp(client):
    response = client.get("/docs")
    assert response.status_code == 200
    assert "Content-Security-Policy" not in response.headers


def test_request_id_is_generated_or_reused(client):
    generated = client.get("/health/").headers["X-Request-ID"]
    assert len(generated) == 36
    assert client.get("/health/", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    # unsafe incoming IDs are replaced
    assert client.get("/health/", headers={"X-Request-ID": "bad id\n"}).headers["X-Request-ID"] != "bad id\n"


def test_logs_carry_request_id(client, sample_transaction, caplog, monkeypatch):
    def boom(_df):
        raise RuntimeError("x")

    monkeypatch.setattr(client.app.state.detector, "predict", boom)
    with caplog.at_level(logging.ERROR):
        response = client.post(
            "/api/v1/predict", json=sample_transaction, headers={"X-Request-ID": "trace-me"}
        )
    assert response.status_code == 500
    assert any(getattr(r, "request_id", None) == "trace-me" for r in caplog.records)


def test_cors_disabled_by_default(client):
    response = client.get("/health/", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_cors_allows_configured_origin(make_client):
    client = make_client(cors_origins=["https://app.example"])
    ok = client.get("/health/", headers={"Origin": "https://app.example"})
    assert ok.headers["access-control-allow-origin"] == "https://app.example"
    other = client.get("/health/", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers


def test_trusted_hosts(make_client):
    client = make_client(allowed_hosts=["api.example"])
    assert client.get("/health/").status_code == 400  # TestClient uses Host: testserver
    assert client.get("/health/", headers={"Host": "api.example"}).status_code == 200


# --- Rate limiting ---------------------------------------------------------


def test_rate_limit(make_client, sample_transaction):
    client = make_client(rate_limit_per_minute=2)
    first = client.post("/api/v1/predict", json=sample_transaction)
    assert first.headers["X-RateLimit-Remaining"] == "1"
    assert client.post("/api/v1/predict", json=sample_transaction).status_code == 200
    blocked = client.post("/api/v1/predict", json=sample_transaction)
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) > 0
    # health endpoints are not rate limited
    assert client.get("/health/").status_code == 200


def test_rate_limits_are_separate_per_api_key(make_client, sample_transaction):
    client = make_client(rate_limit_per_minute=1)
    assert (
        client.post("/api/v1/predict", json=sample_transaction, headers={"X-API-Key": "a"}).status_code == 200
    )
    assert (
        client.post("/api/v1/predict", json=sample_transaction, headers={"X-API-Key": "b"}).status_code == 200
    )
    assert (
        client.post("/api/v1/predict", json=sample_transaction, headers={"X-API-Key": "a"}).status_code == 429
    )


def test_rate_limit_zero_disables(make_client, sample_transaction):
    client = make_client(rate_limit_per_minute=0)
    for _ in range(5):
        assert client.post("/api/v1/predict", json=sample_transaction).status_code == 200


def test_batch_has_its_own_limit(make_client, sample_transaction):
    client = make_client(rate_limit_batch_per_minute=1)
    body = {"transactions": [sample_transaction]}
    assert client.post("/api/v1/predict/batch", json=body).status_code == 200
    assert client.post("/api/v1/predict/batch", json=body).status_code == 429
    assert client.post("/api/v1/predict", json=sample_transaction).status_code == 200


# --- Authentication --------------------------------------------------------


def test_auth_disabled_allows_requests_without_key(client, sample_transaction):
    assert client.post("/api/v1/predict", json=sample_transaction).status_code == 200


def test_auth_missing_key_returns_401(auth_client, sample_transaction):
    response = auth_client.post("/api/v1/predict", json=sample_transaction)
    assert response.status_code == 401
    assert response.json()["detail"] == "API key required"


def test_auth_wrong_key_returns_401(auth_client, sample_transaction):
    response = auth_client.post("/api/v1/predict", json=sample_transaction, headers={"X-API-Key": "wrong"})
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid API key"


@pytest.mark.parametrize("path", ["/api/v1/predict", "/api/v1/explain"])
def test_auth_correct_key_succeeds(auth_client, sample_transaction, path):
    response = auth_client.post(path, json=sample_transaction, headers={"X-API-Key": TEST_API_KEY})
    assert response.status_code == 200


@pytest.mark.parametrize("path", ["/health/info", "/metrics/health-metrics"])
def test_auth_protects_info_endpoints(auth_client, path):
    assert auth_client.get(path).status_code == 401
    assert auth_client.get(path, headers={"X-API-Key": TEST_API_KEY}).status_code == 200


@pytest.mark.parametrize("path", ["/health/", "/health/live", "/health/ready", "/metrics/"])
def test_auth_leaves_probes_public(auth_client, path):
    assert auth_client.get(path).status_code == 200


@pytest.mark.parametrize("key", ["", "your-secret-api-key", "your-secret-api-key-change-this"])
def test_startup_refuses_placeholder_api_key(test_config, key):
    test_config.enable_auth = True
    test_config.api_key = key
    with pytest.raises(RuntimeError, match="API_KEY"):
        validate_security_config(test_config)


@pytest.mark.parametrize(
    ("path", "template"),
    [
        ("/health/", "/health/"),
        ("/api/v1/predict", "/api/v1/predict"),
        ("/docs", "/docs"),
    ],
)
def test_route_template_labels(client, path, template):
    if path.startswith("/api"):
        client.post(path, json={})
    else:
        client.get(path)
    assert f'endpoint="{template}"' in client.get("/metrics/").text


# --- Error paths -----------------------------------------------------------


@pytest.mark.parametrize(
    ("method_name", "path", "body"),
    [
        ("predict", "/api/v1/predict/batch", "batch"),
        ("explain_prediction", "/api/v1/explain", "single"),
    ],
)
def test_internal_errors_are_masked(client, sample_transaction, monkeypatch, method_name, path, body):
    def boom(*_args, **_kwargs):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(client.app.state.detector, method_name, boom)
    payload = {"transactions": [sample_transaction]} if body == "batch" else sample_transaction
    response = client.post(path, json=payload)
    assert response.status_code == 500
    assert "secret internal detail" not in response.text


def test_explain_without_explainer_is_503(client, sample_transaction):
    client.app.state.detector.explainer = None
    assert client.post("/api/v1/explain", json=sample_transaction).status_code == 503


def test_unhandled_exception_returns_request_id(client, monkeypatch):
    from src.api.routes import health

    def boom():
        raise RuntimeError("secret")

    monkeypatch.setattr(health.psutil, "virtual_memory", boom)
    # The app is already started by `client`; this client returns 500s instead of re-raising.
    raw_client = TestClient(client.app, raise_server_exceptions=False)
    response = raw_client.get("/health/live", headers={"X-Request-ID": "trace-500"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error", "request_id": "trace-500"}


# --- Drift monitoring ------------------------------------------------------


def _random_transactions(n, seed, shift_v1=0.0):
    import numpy as np

    from src.utils.config import RAW_FEATURE_COLUMNS

    rng = np.random.default_rng(seed)
    rows = []
    for values in rng.normal(size=(n, len(RAW_FEATURE_COLUMNS))):
        tx = dict(zip(RAW_FEATURE_COLUMNS, values.tolist(), strict=True))
        tx["Amount"] = abs(tx["Amount"]) * 100
        tx["V1"] += shift_v1
        rows.append(tx)
    return rows


def _psi_values(metrics_text):
    values = {}
    for line in metrics_text.splitlines():
        if line.startswith("fraud_feature_psi{"):
            feature = line.split('feature="')[1].split('"')[0]
            values[feature] = float(line.split()[-1])
    return values


def test_drift_not_reported_below_min_samples(client, sample_transaction):
    client.post("/api/v1/predict", json=sample_transaction)
    text = client.get("/metrics/").text
    assert "fraud_drift_window_samples 1.0" in text
    assert _psi_values(text) == {}


def test_drift_detects_shifted_feature(client):
    client.post(
        "/api/v1/predict/batch", json={"transactions": _random_transactions(300, seed=1, shift_v1=3.0)}
    )
    psi_values = _psi_values(client.get("/metrics/").text)
    assert psi_values["V1"] > 0.2
    assert psi_values["V3"] < 0.2  # unshifted features stay stable


def test_drift_in_health_metrics(client):
    client.post("/api/v1/predict/batch", json={"transactions": _random_transactions(100, seed=2)})
    drift = client.get("/metrics/health-metrics").json()["drift"]
    assert drift["enabled"] is True
    assert drift["window_samples"] == 100
    assert drift["reported"] is True
    assert len(drift["top_feature_psi"]) == 5


def test_drift_disabled_for_models_without_reference(client, sample_transaction):
    client.app.state.drift_monitor = None
    client.post("/api/v1/predict", json=sample_transaction)
    assert client.get("/metrics/health-metrics").json()["drift"] == {"enabled": False}
