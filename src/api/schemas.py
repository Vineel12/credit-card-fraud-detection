"""Request and response models (Pydantic v2)."""

from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict, Field

MAX_BATCH_SIZE = 1000


class TransactionData(BaseModel):
    """One card transaction in the Kaggle dataset's format.

    V1..V28 are anonymised PCA components. `Time` is accepted for
    compatibility but current models ignore it.
    """

    # Reject unknown fields (catches typos) and NaN/inf values.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    Time: float = Field(
        ..., description="Seconds since the first transaction in the dataset (ignored by v2+ models)"
    )
    V1: float = Field(..., description="PCA component 1")
    V2: float = Field(..., description="PCA component 2")
    V3: float = Field(..., description="PCA component 3")
    V4: float = Field(..., description="PCA component 4")
    V5: float = Field(..., description="PCA component 5")
    V6: float = Field(..., description="PCA component 6")
    V7: float = Field(..., description="PCA component 7")
    V8: float = Field(..., description="PCA component 8")
    V9: float = Field(..., description="PCA component 9")
    V10: float = Field(..., description="PCA component 10")
    V11: float = Field(..., description="PCA component 11")
    V12: float = Field(..., description="PCA component 12")
    V13: float = Field(..., description="PCA component 13")
    V14: float = Field(..., description="PCA component 14")
    V15: float = Field(..., description="PCA component 15")
    V16: float = Field(..., description="PCA component 16")
    V17: float = Field(..., description="PCA component 17")
    V18: float = Field(..., description="PCA component 18")
    V19: float = Field(..., description="PCA component 19")
    V20: float = Field(..., description="PCA component 20")
    V21: float = Field(..., description="PCA component 21")
    V22: float = Field(..., description="PCA component 22")
    V23: float = Field(..., description="PCA component 23")
    V24: float = Field(..., description="PCA component 24")
    V25: float = Field(..., description="PCA component 25")
    V26: float = Field(..., description="PCA component 26")
    V27: float = Field(..., description="PCA component 27")
    V28: float = Field(..., description="PCA component 28")
    Amount: float = Field(..., ge=0, description="Transaction amount")


class BatchTransactionData(BaseModel):
    transactions: List[TransactionData] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"1 to {MAX_BATCH_SIZE} transactions",
    )


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction_id: str
    is_fraud: bool
    fraud_probability: float
    confidence_score: float = Field(..., description="max(p, 1 - p)")
    model_version: str
    processing_time_ms: float
    timestamp: float
    threshold_used: float


class BatchPredictionResponse(BaseModel):
    prediction_id: str
    predictions: List[PredictionResponse]
    total_transactions: int
    fraud_count: int
    processing_time_ms: float
    timestamp: float


class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    importance: float


class ExplanationResponse(BaseModel):
    prediction_id: str
    prediction: PredictionResponse
    explanation: Dict[str, Any]
    top_features: List[FeatureContribution]


# --- Review and feedback (Phase 7.2) -----------------------------------------


class FeedbackRequest(BaseModel):
    """An analyst's verdict on a scored transaction."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: str = Field(..., min_length=1, max_length=100)
    is_fraud: bool = Field(..., description="True = confirmed fraud, False = legitimate")
    analyst: str | None = Field(None, max_length=100, description="Who reviewed it")
    note: str | None = Field(None, max_length=1000)


class FeedbackInfo(BaseModel):
    is_fraud: bool
    analyst: str | None
    note: str | None
    labelled_at: str


class StoredPrediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction_id: str
    request_id: str | None
    created_at: str
    source: str = Field(..., description="single | batch | explain")
    model_version: str
    threshold: float
    fraud_probability: float
    is_fraud: bool = Field(..., description="The model's decision")
    transaction: Dict[str, float]
    feedback: FeedbackInfo | None = Field(None, description="The analyst's verdict, if reviewed")


class ActivateModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(None, max_length=500, description="Why (kept in the registry history)")
    by: str | None = Field(None, max_length=100, description="Who made the change")
