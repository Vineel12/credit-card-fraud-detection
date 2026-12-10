"""Prediction endpoints for fraud detection.

Routes are plain ``def`` functions on purpose: model inference is CPU-bound,
so FastAPI runs them in its thread pool instead of blocking the event loop.
"""

import logging
import time
import uuid
from typing import Any, Dict, List

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request

from ...models.fraud_detector import FraudDetector
from ..audit import AuditLogger
from ..dependencies import (
    batch_rate_limit,
    get_audit_logger,
    get_trained_detector,
    predict_rate_limit,
)
from ..schemas import (
    BatchPredictionResponse,
    BatchTransactionData,
    ExplanationResponse,
    PredictionResponse,
    TransactionData,
)
from .metrics import record_predictions

router = APIRouter()
logger = logging.getLogger(__name__)


def _prediction_response(
    prediction_id: str, result: Dict[str, Any], i: int, processing_time_ms: float
) -> PredictionResponse:
    probability = float(result["probabilities"][i])
    return PredictionResponse(
        prediction_id=prediction_id,
        is_fraud=bool(result["predictions"][i]),
        fraud_probability=probability,
        confidence_score=max(probability, 1 - probability),
        model_version=result["model_version"],
        processing_time_ms=processing_time_ms,
        timestamp=time.time(),
        threshold_used=float(result["threshold"]),
    )


def _observe_drift(
    request: Request, detector: FraudDetector, payloads: List[Dict[str, Any]], result: Dict[str, Any]
) -> None:
    """Feed scored requests to the drift monitor (runs after the response is sent)."""
    monitor = getattr(request.app.state, "drift_monitor", None)
    if monitor is None:
        return
    try:
        features = detector.raw_feature_values(pd.DataFrame(payloads))
        monitor.observe(features, result["probabilities"])
    except Exception:
        logger.exception("Drift monitor update failed")


SOURCES = {"prediction": "single", "batch_prediction": "batch", "explanation": "explain"}


def _persist(request: Request, audit: AuditLogger, records: List[Dict[str, Any]]) -> None:
    """Write scored transactions to the audit log and the prediction store (after the response)."""
    audit.write_many(records)
    store = getattr(request.app.state, "prediction_store", None)
    if store is None:
        return
    try:
        store.save_predictions({**r, "source": SOURCES[r["event"]]} for r in records)
    except Exception:
        # A storage problem must never fail a prediction that was already returned.
        logger.exception("Failed to store predictions")


def _audit_record(
    request: Request, prediction: PredictionResponse, transaction: Dict[str, Any], event: str
) -> Dict[str, Any]:
    return {
        "event": event,
        "request_id": getattr(request.state, "request_id", None),
        "prediction_id": prediction.prediction_id,
        "model_version": prediction.model_version,
        "threshold": prediction.threshold_used,
        "fraud_probability": prediction.fraud_probability,
        "is_fraud": prediction.is_fraud,
        "transaction": transaction,
    }


@router.post("/predict", response_model=PredictionResponse, dependencies=[Depends(predict_rate_limit)])
def predict_fraud(
    transaction: TransactionData,
    request: Request,
    background_tasks: BackgroundTasks,
    detector: FraudDetector = Depends(get_trained_detector),
    audit: AuditLogger = Depends(get_audit_logger),
) -> PredictionResponse:
    """Score a single transaction."""
    start = time.perf_counter()
    payload = transaction.model_dump()
    try:
        result = detector.predict(pd.DataFrame([payload]))
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500, detail="Prediction failed. See server logs for details."
        ) from None

    duration = time.perf_counter() - start
    response = _prediction_response(str(uuid.uuid4()), result, 0, duration * 1000)
    record_predictions("single", result["predictions"], duration)
    background_tasks.add_task(_observe_drift, request, detector, [payload], result)
    background_tasks.add_task(
        _persist, request, audit, [_audit_record(request, response, payload, "prediction")]
    )
    return response


@router.post(
    "/predict/batch", response_model=BatchPredictionResponse, dependencies=[Depends(batch_rate_limit)]
)
def predict_fraud_batch(
    batch: BatchTransactionData,
    request: Request,
    background_tasks: BackgroundTasks,
    detector: FraudDetector = Depends(get_trained_detector),
    audit: AuditLogger = Depends(get_audit_logger),
) -> BatchPredictionResponse:
    """Score up to 1000 transactions in one call."""
    start = time.perf_counter()
    payloads = [t.model_dump() for t in batch.transactions]
    try:
        result = detector.predict(pd.DataFrame(payloads))
    except Exception:
        logger.exception("Batch prediction failed")
        raise HTTPException(
            status_code=500, detail="Batch prediction failed. See server logs for details."
        ) from None

    duration = time.perf_counter() - start
    batch_id = str(uuid.uuid4())
    predictions: List[PredictionResponse] = [
        # per-item time is not measured separately; the batch total is reported below
        _prediction_response(f"{batch_id}_{i}", result, i, processing_time_ms=0.0)
        for i in range(len(payloads))
    ]
    record_predictions("batch", result["predictions"], duration)
    background_tasks.add_task(_observe_drift, request, detector, payloads, result)
    background_tasks.add_task(
        _persist,
        request,
        audit,
        [
            _audit_record(request, p, payload, "batch_prediction")
            for p, payload in zip(predictions, payloads, strict=True)
        ],
    )
    return BatchPredictionResponse(
        prediction_id=batch_id,
        predictions=predictions,
        total_transactions=len(payloads),
        fraud_count=int(sum(result["predictions"])),
        processing_time_ms=duration * 1000,
        timestamp=time.time(),
    )


@router.post("/explain", response_model=ExplanationResponse, dependencies=[Depends(predict_rate_limit)])
def explain_prediction(
    transaction: TransactionData,
    request: Request,
    background_tasks: BackgroundTasks,
    num_features: int = Query(5, ge=1, le=50, description="How many top features to return"),
    detector: FraudDetector = Depends(get_trained_detector),
    audit: AuditLogger = Depends(get_audit_logger),
) -> ExplanationResponse:
    """Score a transaction and explain the score with SHAP values."""
    if detector.explainer is None:
        raise HTTPException(status_code=503, detail="SHAP explainer not available")

    start = time.perf_counter()
    payload = transaction.model_dump()
    df = pd.DataFrame([payload])
    try:
        result = detector.predict(df)
        explanation = detector.explain_prediction(df, num_features)[0]
    except Exception:
        logger.exception("Explanation failed")
        raise HTTPException(
            status_code=500, detail="Explanation failed. See server logs for details."
        ) from None

    duration = time.perf_counter() - start
    prediction = _prediction_response(str(uuid.uuid4()), result, 0, duration * 1000)
    record_predictions("explain", result["predictions"], duration)
    background_tasks.add_task(_observe_drift, request, detector, [payload], result)
    background_tasks.add_task(
        _persist, request, audit, [_audit_record(request, prediction, payload, "explanation")]
    )

    return ExplanationResponse(
        prediction_id=prediction.prediction_id,
        prediction=prediction,
        explanation={
            "expected_value": explanation["expected_value"],
            "feature_names": detector.feature_names,
            "shap_values": explanation["shap_values"],
        },
        top_features=[
            {**item, "importance": abs(item["shap_value"])} for item in explanation["top_features"]
        ],
    )
