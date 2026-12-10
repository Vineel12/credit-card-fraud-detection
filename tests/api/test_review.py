from tests.conftest import TEST_API_KEY


def _predict(client, transaction):
    response = client.post("/api/v1/predict", json=transaction)
    assert response.status_code == 200
    return response.json()


def test_predictions_are_stored(client, sample_transaction):
    prediction = _predict(client, sample_transaction)
    stored = client.get(f"/api/v1/predictions/{prediction['prediction_id']}")
    assert stored.status_code == 200
    body = stored.json()
    assert body["fraud_probability"] == prediction["fraud_probability"]
    assert body["source"] == "single"
    assert body["transaction"]["Amount"] == sample_transaction["Amount"]
    assert body["feedback"] is None


def test_batch_and_explain_are_stored(client, sample_transaction):
    batch = client.post("/api/v1/predict/batch", json={"transactions": [sample_transaction] * 2}).json()
    explained = client.post("/api/v1/explain", json=sample_transaction).json()
    sources = {p["prediction_id"]: p["source"] for p in client.get("/api/v1/predictions").json()}
    assert sources[batch["predictions"][0]["prediction_id"]] == "batch"
    assert sources[explained["prediction_id"]] == "explain"


def test_feedback_round_trip(client, sample_transaction):
    prediction = _predict(client, sample_transaction)
    response = client.post(
        "/api/v1/feedback",
        json={
            "prediction_id": prediction["prediction_id"],
            "is_fraud": True,
            "analyst": "ana",
            "note": "chargeback",
        },
    )
    assert response.status_code == 201
    assert response.json()["feedback"]["is_fraud"] is True
    stats = client.get("/api/v1/feedback/stats").json()
    assert stats["overall"]["labelled"] == 1
    # the model said "legit" for this all-zero transaction, the analyst said fraud: a missed fraud
    assert stats["overall"]["confusion_matrix"]["fn"] == 1


def test_review_queue(client, sample_transaction):
    fraud = {**sample_transaction, "V1": 4.0, "V2": -4.0}
    flagged = _predict(client, fraud)
    _predict(client, sample_transaction)
    queue = client.get("/api/v1/predictions", params={"flagged_only": True, "unlabelled_only": True}).json()
    assert [p["prediction_id"] for p in queue] == [flagged["prediction_id"]]


def test_feedback_validation(client, sample_transaction):
    assert (
        client.post("/api/v1/feedback", json={"prediction_id": "nope", "is_fraud": True}).status_code == 404
    )
    prediction = _predict(client, sample_transaction)
    bad = {"prediction_id": prediction["prediction_id"], "is_fraud": "maybe"}
    assert client.post("/api/v1/feedback", json=bad).status_code == 422
    extra = {"prediction_id": prediction["prediction_id"], "is_fraud": True, "score": 1}
    assert client.post("/api/v1/feedback", json=extra).status_code == 422
    assert client.get("/api/v1/predictions/nope").status_code == 404
    assert client.get("/api/v1/predictions", params={"limit": 0}).status_code == 422


def test_store_can_be_disabled(make_client, sample_transaction):
    client = make_client(prediction_store_enabled=False)
    assert client.post("/api/v1/predict", json=sample_transaction).status_code == 200
    assert client.get("/api/v1/predictions").status_code == 503
    assert client.post("/api/v1/feedback", json={"prediction_id": "x", "is_fraud": True}).status_code == 503


def test_review_endpoints_require_auth(auth_client):
    for method, path in (("get", "/api/v1/predictions"), ("get", "/api/v1/feedback/stats")):
        assert getattr(auth_client, method)(path).status_code == 401
        assert getattr(auth_client, method)(path, headers={"X-API-Key": TEST_API_KEY}).status_code == 200
    assert (
        auth_client.post("/api/v1/feedback", json={"prediction_id": "x", "is_fraud": True}).status_code == 401
    )
