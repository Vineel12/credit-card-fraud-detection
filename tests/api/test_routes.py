import pytest

from src.api.main import validate_security_config


# --- Basic endpoints -------------------------------------------------------

def test_health_check(client):
    response = client.get("/health/")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_liveness_does_not_block(client):
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json()["alive"] is True


def test_metrics_endpoint(client):
    response = client.get("/metrics/")
    assert response.status_code == 200
    assert "api_requests_total" in response.text


def test_health_metrics_endpoint(trained_client, sample_transaction):
    """Used to crash with AttributeError on labelled prometheus metrics."""
    trained_client.post("/api/v1/predict", json=sample_transaction)
    response = trained_client.get("/metrics/health-metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["model"]["model_loaded"] is True
    assert "total_predictions" in body["api"]


def test_security_headers(client):
    response = client.get("/health/")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert "Content-Security-Policy" in response.headers


# --- Predictions -----------------------------------------------------------

def test_predict_uses_detector_threshold(trained_client, trained_detector, sample_transaction):
    response = trained_client.post("/api/v1/predict", json=sample_transaction)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["threshold_used"] == trained_detector.threshold


def test_predict_rejects_negative_amount(trained_client, sample_transaction):
    sample_transaction["Amount"] = -1
    response = trained_client.post("/api/v1/predict", json=sample_transaction)
    assert response.status_code == 422


def test_prediction_error_does_not_leak_details(trained_client, trained_detector,
                                                sample_transaction, monkeypatch):
    def boom(_df):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(trained_detector, "predict", boom)
    response = trained_client.post("/api/v1/predict", json=sample_transaction)
    assert response.status_code == 500
    assert "secret internal detail" not in response.text


# --- Authentication --------------------------------------------------------

def test_auth_disabled_allows_requests_without_key(trained_client, sample_transaction):
    response = trained_client.post("/api/v1/predict", json=sample_transaction)
    assert response.status_code == 200


def test_auth_missing_key_returns_401(auth_client, sample_transaction):
    response = auth_client.post("/api/v1/predict", json=sample_transaction)
    assert response.status_code == 401
    assert response.json()["detail"] == "API key required"


def test_auth_wrong_key_returns_401(auth_client, sample_transaction):
    response = auth_client.post("/api/v1/predict", json=sample_transaction,
                                headers={"X-API-Key": "wrong"})
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid API key"


def test_auth_correct_key_succeeds(auth_client, sample_transaction):
    response = auth_client.post("/api/v1/predict", json=sample_transaction,
                                headers={"X-API-Key": "test-api-key"})
    assert response.status_code == 200


@pytest.mark.parametrize("path", ["/health/info", "/metrics/health-metrics"])
def test_auth_protects_info_endpoints(auth_client, path):
    assert auth_client.get(path).status_code == 401
    assert auth_client.get(path, headers={"X-API-Key": "test-api-key"}).status_code == 200


@pytest.mark.parametrize("path", ["/health/", "/health/live", "/health/ready", "/metrics/"])
def test_auth_leaves_probes_public(auth_client, path):
    assert auth_client.get(path).status_code == 200


@pytest.mark.parametrize("key", ["", "your-secret-api-key", "your-secret-api-key-change-this"])
def test_startup_refuses_placeholder_api_key(test_config, key):
    test_config.enable_auth = True
    test_config.api_key = key
    with pytest.raises(RuntimeError, match="API_KEY"):
        validate_security_config(test_config)
