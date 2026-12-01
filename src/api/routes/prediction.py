"""Prediction endpoints for fraud detection."""

from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import time
import uuid
import logging

from ..dependencies import get_fraud_detector, get_config
from ...models.fraud_detector import FraudDetector
from ...utils.config import Config


router = APIRouter()
logger = logging.getLogger(__name__)


class TransactionData(BaseModel):
    """Transaction data model for fraud prediction."""
    Time: float = Field(..., description="Time elapsed between this transaction and first transaction in dataset")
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
    
    @validator('Amount')
    def validate_amount(cls, v):
        if v < 0:
            raise ValueError('Amount must be non-negative')
        return v


class BatchTransactionData(BaseModel):
    """Batch transaction data for multiple predictions."""
    transactions: List[TransactionData] = Field(..., description="List of transactions to predict")
    
    @validator('transactions')
    def validate_transactions(cls, v):
        if len(v) == 0:
            raise ValueError('At least one transaction is required')
        if len(v) > 1000:  # Reasonable batch limit
            raise ValueError('Maximum 1000 transactions per batch')
        return v


class PredictionResponse(BaseModel):
    """Response model for fraud prediction."""
    prediction_id: str
    is_fraud: bool
    fraud_probability: float
    confidence_score: float
    model_version: str
    processing_time_ms: float
    timestamp: float
    threshold_used: float


class BatchPredictionResponse(BaseModel):
    """Response model for batch fraud predictions."""
    prediction_id: str
    predictions: List[PredictionResponse]
    total_transactions: int
    fraud_count: int
    processing_time_ms: float
    timestamp: float


class ExplanationResponse(BaseModel):
    """Response model for prediction explanation."""
    prediction_id: str
    prediction: PredictionResponse
    explanation: Dict[str, Any]
    top_features: List[Dict[str, Any]]


@router.post("/predict", response_model=PredictionResponse)
async def predict_fraud(
    transaction: TransactionData,
    background_tasks: BackgroundTasks,
    detector: FraudDetector = Depends(get_fraud_detector),
    config: Config = Depends(get_config)
) -> PredictionResponse:
    """Predict fraud for a single transaction."""
    if not detector.is_trained:
        raise HTTPException(status_code=503, detail="Model is not trained")
    
    start_time = time.time()
    prediction_id = str(uuid.uuid4())
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([transaction.dict()])
        
        # Get prediction
        result = detector.predict(df)
        
        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000
        
        # Create response
        response = PredictionResponse(
            prediction_id=prediction_id,
            is_fraud=bool(result['predictions'][0]),
            fraud_probability=float(result['probabilities'][0]),
            confidence_score=max(result['probabilities'][0], 1 - result['probabilities'][0]),
            model_version=result['model_version'],
            processing_time_ms=processing_time,
            timestamp=time.time(),
            threshold_used=result['threshold']
        )
        
        # Log prediction (background task)
        background_tasks.add_task(
            log_prediction,
            prediction_id,
            transaction.dict(),
            response.dict(),
            config
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Prediction failed. See server logs for details.")


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_fraud_batch(
    batch_data: BatchTransactionData,
    background_tasks: BackgroundTasks,
    detector: FraudDetector = Depends(get_fraud_detector),
    config: Config = Depends(get_config)
) -> BatchPredictionResponse:
    """Predict fraud for multiple transactions."""
    if not detector.is_trained:
        raise HTTPException(status_code=503, detail="Model is not trained")
    
    start_time = time.time()
    prediction_id = str(uuid.uuid4())
    
    try:
        # Convert to DataFrame
        transactions_dict = [t.dict() for t in batch_data.transactions]
        df = pd.DataFrame(transactions_dict)
        
        # Get predictions
        result = detector.predict(df)
        
        # Create individual prediction responses
        predictions = []
        for i in range(len(batch_data.transactions)):
            pred_response = PredictionResponse(
                prediction_id=f"{prediction_id}_{i}",
                is_fraud=bool(result['predictions'][i]),
                fraud_probability=float(result['probabilities'][i]),
                confidence_score=max(result['probabilities'][i], 1 - result['probabilities'][i]),
                model_version=result['model_version'],
                processing_time_ms=0,  # Will be set for batch
                timestamp=time.time(),
                threshold_used=result['threshold']
            )
            predictions.append(pred_response)
        
        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000
        
        # Create batch response
        response = BatchPredictionResponse(
            prediction_id=prediction_id,
            predictions=predictions,
            total_transactions=len(batch_data.transactions),
            fraud_count=sum(result['predictions']),
            processing_time_ms=processing_time,
            timestamp=time.time()
        )
        
        # Log batch prediction (background task)
        background_tasks.add_task(
            log_batch_prediction,
            prediction_id,
            transactions_dict,
            response.dict(),
            config
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Batch prediction failed. See server logs for details.")


@router.post("/explain", response_model=ExplanationResponse)
async def explain_prediction(
    transaction: TransactionData,
    num_features: int = 5,
    detector: FraudDetector = Depends(get_fraud_detector),
    config: Config = Depends(get_config)
) -> ExplanationResponse:
    """Get prediction explanation using SHAP."""
    if not detector.is_trained:
        raise HTTPException(status_code=503, detail="Model is not trained")
    
    if detector.explainer is None:
        raise HTTPException(status_code=503, detail="SHAP explainer not available")
    
    start_time = time.time()
    prediction_id = str(uuid.uuid4())
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([transaction.dict()])
        
        # Get prediction
        prediction_result = detector.predict(df)
        
        # Get explanation
        explanation_result = detector.explain_prediction(df, num_features)
        
        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000
        
        # Create prediction response
        prediction_response = PredictionResponse(
            prediction_id=prediction_id,
            is_fraud=bool(prediction_result['predictions'][0]),
            fraud_probability=float(prediction_result['probabilities'][0]),
            confidence_score=max(prediction_result['probabilities'][0], 1 - prediction_result['probabilities'][0]),
            model_version=prediction_result['model_version'],
            processing_time_ms=processing_time,
            timestamp=time.time(),
            threshold_used=prediction_result['threshold']
        )
        
        # Format explanation
        explanation = explanation_result[0]
        top_features = [
            {
                "feature": feature,
                "value": float(transaction.dict()[feature]),
                "shap_value": float(shap_value),
                "importance": abs(float(shap_value))
            }
            for feature, shap_value in explanation['top_features']
        ]
        
        response = ExplanationResponse(
            prediction_id=prediction_id,
            prediction=prediction_response,
            explanation={
                "expected_value": explanation['expected_value'],
                "shap_values": explanation['shap_values']
            },
            top_features=top_features
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Explanation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Explanation failed. See server logs for details.")


async def log_prediction(
    prediction_id: str,
    transaction_data: Dict[str, Any],
    prediction_result: Dict[str, Any],
    config: Config
) -> None:
    """Log prediction for audit purposes."""
    try:
        log_entry = {
            "prediction_id": prediction_id,
            "transaction": transaction_data,
            "prediction": prediction_result,
            "timestamp": time.time()
        }
        
        # Here you would typically save to database or audit log
        logger.info(f"Prediction logged: {prediction_id}")
        
    except Exception as e:
        logger.error(f"Failed to log prediction: {e}")


async def log_batch_prediction(
    prediction_id: str,
    transactions_data: List[Dict[str, Any]],
    prediction_result: Dict[str, Any],
    config: Config
) -> None:
    """Log batch prediction for audit purposes."""
    try:
        log_entry = {
            "batch_prediction_id": prediction_id,
            "transaction_count": len(transactions_data),
            "prediction_summary": {
                "total": prediction_result['total_transactions'],
                "fraud_count": prediction_result['fraud_count'],
                "processing_time_ms": prediction_result['processing_time_ms']
            },
            "timestamp": time.time()
        }
        
        # Here you would typically save to database or audit log
        logger.info(f"Batch prediction logged: {prediction_id}")
        
    except Exception as e:
        logger.error(f"Failed to log batch prediction: {e}")