import threading

import pytest

from src.storage.prediction_store import PredictionNotFound, PredictionStore


def _record(pid, prob, is_fraud, version="v1", amount=10.0):
    return {
        "prediction_id": pid,
        "request_id": f"req-{pid}",
        "source": "single",
        "model_version": version,
        "threshold": 0.5,
        "fraud_probability": prob,
        "is_fraud": is_fraud,
        "transaction": {"V1": 1.0, "Amount": amount},
    }


@pytest.fixture
def store(tmp_path):
    s = PredictionStore(tmp_path / "db" / "predictions.db")
    yield s
    s.close()


def test_save_and_get(store):
    assert store.save_predictions([_record("a", 0.9, True)]) == 1
    p = store.get_prediction("a")
    assert p["is_fraud"] is True and p["fraud_probability"] == 0.9
    assert p["transaction"] == {"V1": 1.0, "Amount": 10.0}
    assert p["feedback"] is None
    assert store.get_prediction("missing") is None


def test_duplicate_ids_are_ignored(store):
    store.save_predictions([_record("a", 0.9, True)])
    assert store.save_predictions([_record("a", 0.1, False)]) == 0
    assert store.get_prediction("a")["fraud_probability"] == 0.9


def test_feedback_is_recorded_and_replaced(store):
    store.save_predictions([_record("a", 0.9, True)])
    first = store.record_feedback("a", is_fraud=False, analyst="ana", note="refund")
    assert first["feedback"]["is_fraud"] is False and first["feedback"]["analyst"] == "ana"
    second = store.record_feedback("a", is_fraud=True, analyst="bob")
    assert second["feedback"] == {**second["feedback"], "is_fraud": True, "analyst": "bob", "note": None}


def test_feedback_for_unknown_prediction(store):
    with pytest.raises(PredictionNotFound):
        store.record_feedback("nope", is_fraud=True)


def test_review_queue_filters(store):
    store.save_predictions([_record("a", 0.95, True), _record("b", 0.8, True), _record("c", 0.01, False)])
    store.record_feedback("a", is_fraud=True)
    queue = store.list_predictions(flagged_only=True, unlabelled_only=True)
    assert [p["prediction_id"] for p in queue] == ["b"]
    assert {p["prediction_id"] for p in store.list_predictions(min_probability=0.5)} == {"a", "b"}
    assert len(store.list_predictions(limit=2)) == 2
    assert len(store.list_predictions(limit=2, offset=2)) == 1


def test_feedback_stats(store):
    store.save_predictions(
        [
            _record("tp", 0.9, True, "v1"),
            _record("fp", 0.8, True, "v1"),
            _record("fn", 0.1, False, "v1"),
            _record("tn", 0.0, False, "v2"),
            _record("unlabelled", 0.7, True, "v2"),
        ]
    )
    for pid, label in (("tp", True), ("fp", False), ("fn", True), ("tn", False)):
        store.record_feedback(pid, is_fraud=label)
    stats = store.feedback_stats()
    assert stats["predictions"] == 5
    assert stats["overall"]["labelled"] == 4
    assert stats["overall"]["confusion_matrix"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert stats["overall"]["precision"] == 0.5 and stats["overall"]["recall"] == 0.5
    assert stats["by_model_version"]["v2"]["precision"] is None  # nothing flagged and labelled


def test_labelled_transactions_for_retraining(store):
    store.save_predictions([_record("a", 0.9, True, amount=1.0), _record("b", 0.1, False, amount=2.0)])
    store.record_feedback("b", is_fraud=True)
    rows = store.labelled_transactions()
    assert rows == [
        {"transaction": {"V1": 1.0, "Amount": 2.0}, "label": 1, "created_at": rows[0]["created_at"]}
    ]


def test_data_survives_reopening(tmp_path):
    path = tmp_path / "p.db"
    s = PredictionStore(path)
    s.save_predictions([_record("a", 0.9, True)])
    s.record_feedback("a", is_fraud=True)
    s.close()
    reopened = PredictionStore(path)
    assert reopened.get_prediction("a")["feedback"]["is_fraud"] is True
    reopened.close()


def test_concurrent_writes(store):
    """Routes run in a thread pool; the store must not lose or corrupt rows."""

    def write(start):
        store.save_predictions([_record(f"t{start}-{i}", 0.5, False) for i in range(50)])

    threads = [threading.Thread(target=write, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.feedback_stats()["predictions"] == 400
