"""Review endpoints: browse stored predictions and record analyst feedback.

Analysts confirm or correct the model's decisions. The verdicts show how the
model performs on reviewed cases and become training data for retraining.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query

from ...storage.prediction_store import PredictionNotFound, PredictionStore
from ..dependencies import get_prediction_store
from ..schemas import FeedbackRequest, StoredPrediction

router = APIRouter()


@router.post("/feedback", response_model=StoredPrediction, status_code=201)
def record_feedback(
    feedback: FeedbackRequest, store: PredictionStore = Depends(get_prediction_store)
) -> Dict[str, Any]:
    """Record (or replace) an analyst's verdict on a prediction."""
    try:
        return store.record_feedback(
            feedback.prediction_id, feedback.is_fraud, feedback.analyst, feedback.note
        )
    except PredictionNotFound:
        raise HTTPException(status_code=404, detail="Unknown prediction_id") from None


@router.get("/feedback/stats")
def feedback_stats(store: PredictionStore = Depends(get_prediction_store)) -> Dict[str, Any]:
    """The model's decisions compared with analysts' verdicts (overall and per model version)."""
    return store.feedback_stats()


@router.get("/predictions", response_model=List[StoredPrediction])
def list_predictions(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    flagged_only: bool = Query(False, description="Only transactions the model flagged as fraud"),
    unlabelled_only: bool = Query(False, description="Only transactions without analyst feedback"),
    min_probability: float | None = Query(None, ge=0, le=1),
    store: PredictionStore = Depends(get_prediction_store),
) -> List[Dict[str, Any]]:
    """Stored predictions, most recent first. `flagged_only` + `unlabelled_only` = review queue."""
    return store.list_predictions(limit, offset, flagged_only, unlabelled_only, min_probability)


@router.get("/predictions/{prediction_id}", response_model=StoredPrediction)
def get_prediction(
    prediction_id: str, store: PredictionStore = Depends(get_prediction_store)
) -> Dict[str, Any]:
    prediction = store.get_prediction(prediction_id)
    if prediction is None:
        raise HTTPException(status_code=404, detail="Unknown prediction_id")
    return prediction
