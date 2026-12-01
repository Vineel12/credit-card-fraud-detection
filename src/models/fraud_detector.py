"""Fraud Detection Model Module."""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List
import joblib
import logging
from pathlib import Path
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import shap

from ..utils.config import Config


# Used when neither FRAUD_THRESHOLD nor the model metadata provide a threshold.
DEFAULT_FRAUD_THRESHOLD = 0.5

# Config fields that describe how the model was trained. Only these are
# written to the metadata file - never secrets, hosts or local paths.
TRAINING_CONFIG_FIELDS = (
    "model_name", "model_version", "feature_columns", "target_column",
    "test_size", "random_state",
)


class FraudDetector:
    """Advanced fraud detection model with XGBoost and SHAP explainability."""
    
    def __init__(self, config: Config):
        """Initialize the fraud detector."""
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Model components
        self.model = None
        self.scaler = None
        self.explainer = None
        self.feature_names = None
        
        # Model metadata
        self.is_trained = False
        self.model_version = config.model_version
        self.training_metrics = {}

        # Decision threshold. FRAUD_THRESHOLD (if set) always wins; otherwise
        # the value saved with the model is used once it is loaded.
        self.threshold = (
            config.fraud_threshold
            if config.fraud_threshold is not None
            else DEFAULT_FRAUD_THRESHOLD
        )
        
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features for training or prediction."""
        # Extract features and target
        X = df[self.config.feature_columns].copy()
        y = df[self.config.target_column].values if self.config.target_column in df.columns else None
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Scale features
        if self.scaler is None:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, y
    
    def train(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Train the fraud detection model."""
        self.logger.info("Starting model training...")
        
        # Prepare data
        X, y = self.prepare_features(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.config.test_size, 
            random_state=self.config.random_state, stratify=y
        )
        
        # Configure XGBoost for imbalanced data
        scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
        
        # Initialize and train model
        self.model = xgb.XGBClassifier(
            objective='binary:logistic',
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=self.config.random_state,
            eval_metric='auc',
            early_stopping_rounds=10,
            verbose=False
        )
        
        # Train with validation
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        # Evaluate model
        metrics = self._evaluate_model(X_test, y_test)
        self.training_metrics = metrics
        self.is_trained = True
        
        # Initialize SHAP explainer
        self._setup_explainer(X_train)
        
        self.logger.info(f"Model training completed. AUC: {metrics['auc']:.4f}")
        return metrics
    
    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Predict fraud probability for transactions."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Prepare features
        X, _ = self.prepare_features(df)
        
        # Get predictions
        fraud_probabilities = self.model.predict_proba(X)[:, 1]
        fraud_predictions = (fraud_probabilities >= self.threshold).astype(int)
        
        results = {
            'predictions': fraud_predictions.tolist(),
            'probabilities': fraud_probabilities.tolist(),
            'threshold': self.threshold,
            'model_version': self.model_version
        }
        
        return results
    
    def explain_prediction(self, df: pd.DataFrame, num_features: int = 5) -> Dict[str, Any]:
        """Generate SHAP explanations for predictions."""
        if not self.is_trained or self.explainer is None:
            raise ValueError("Model and explainer must be initialized")
        
        # Prepare features
        X, _ = self.prepare_features(df)
        
        # Generate SHAP values
        shap_values = self.explainer.shap_values(X)
        
        # Get top features for each prediction
        explanations = []
        for i in range(len(X)):
            # Get feature importance for this prediction
            feature_importance = list(zip(self.feature_names, shap_values[i]))
            feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
            
            explanations.append({
                'top_features': feature_importance[:num_features],
                'shap_values': shap_values[i].tolist(),
                'expected_value': float(self.explainer.expected_value)
            })
        
        return explanations
    
    def get_feature_importance(self) -> List[Tuple[str, float]]:
        """Get feature importance from the trained model."""
        if not self.is_trained:
            raise ValueError("Model must be trained to get feature importance")
        
        importance = self.model.feature_importances_
        feature_importance = list(zip(self.feature_names, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        return feature_importance
    
    def save_model(self, model_dir: Optional[str] = None) -> None:
        """Save the trained model and components."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        if model_dir is None:
            model_dir = self.config.models_dir
        else:
            model_dir = Path(model_dir)
        
        model_dir.mkdir(exist_ok=True)
        
        # Save model components
        joblib.dump(self.model, model_dir / f"model_{self.model_version}.joblib")
        joblib.dump(self.scaler, model_dir / f"scaler_{self.model_version}.joblib")
        
        if self.explainer is not None:
            joblib.dump(self.explainer, model_dir / f"explainer_{self.model_version}.joblib")
        
        # Save metadata (no secrets: only training-relevant settings)
        metadata = {
            'model_version': self.model_version,
            'feature_names': self.feature_names,
            'fraud_threshold': self.threshold,
            'training_metrics': self.training_metrics,
            'training_config': {
                field: getattr(self.config, field) for field in TRAINING_CONFIG_FIELDS
            },
        }
        
        with open(model_dir / f"metadata_{self.model_version}.json", 'w') as f:
            import json
            json.dump(metadata, f, indent=2, default=str)
        
        self.logger.info(f"Model saved to {model_dir}")
    
    def load_model(self, model_dir: Optional[str] = None) -> None:
        """Load a trained model and components."""
        if model_dir is None:
            model_dir = self.config.models_dir
        else:
            model_dir = Path(model_dir)
        
        try:
            # Load model components
            self.model = joblib.load(model_dir / f"model_{self.model_version}.joblib")
            self.scaler = joblib.load(model_dir / f"scaler_{self.model_version}.joblib")
            
            explainer_path = model_dir / f"explainer_{self.model_version}.joblib"
            if explainer_path.exists():
                try:
                    self.explainer = joblib.load(explainer_path)
                except Exception as e:
                    # Pickled explainers break across shap versions. A
                    # TreeExplainer can be rebuilt from the model alone.
                    self.logger.warning(
                        f"Could not unpickle SHAP explainer ({e!r}); rebuilding it from the model"
                    )
                    self._setup_explainer(None)
            
            # Load metadata
            metadata: Dict[str, Any] = {}
            metadata_path = model_dir / f"metadata_{self.model_version}.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    import json
                    metadata = json.load(f)
                    self.feature_names = metadata.get('feature_names', [])
                    self.training_metrics = metadata.get('training_metrics', {})
            self._resolve_threshold(metadata)
            
            self.is_trained = True
            self.logger.info(f"Model loaded from {model_dir}")
            
        except FileNotFoundError as e:
            self.logger.error(f"Model files not found: {e}")
            raise
    
    def _resolve_threshold(self, metadata: Dict[str, Any]) -> None:
        """Pick the decision threshold after loading a model.

        Priority: FRAUD_THRESHOLD env var > threshold saved with the model >
        legacy metadata (old files stored it under 'config') > default.
        """
        if self.config.fraud_threshold is not None:
            self.threshold = self.config.fraud_threshold
            source = "FRAUD_THRESHOLD override"
        elif metadata.get('fraud_threshold') is not None:
            self.threshold = float(metadata['fraud_threshold'])
            source = "model metadata"
        elif metadata.get('config', {}).get('fraud_threshold') is not None:
            self.threshold = float(metadata['config']['fraud_threshold'])
            source = "legacy model metadata"
        else:
            self.threshold = DEFAULT_FRAUD_THRESHOLD
            source = "default"
        self.logger.info(f"Using fraud threshold {self.threshold} ({source})")

    def _evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        # Get predictions
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'auc': roc_auc_score(y_test, y_prob)
        }
        
        return metrics
    
    def _setup_explainer(self, X_train: Optional[np.ndarray]) -> None:
        """Setup SHAP explainer for model interpretability.

        With X_train=None the explainer uses the tree's own path statistics
        (no background data needed), which is how it is rebuilt after loading.
        """
        try:
            if X_train is None:
                self.explainer = shap.TreeExplainer(self.model)
            else:
                # Use a sample for faster explainer initialization
                sample_size = min(100, len(X_train))
                self.explainer = shap.TreeExplainer(self.model, X_train[:sample_size])
            self.logger.info("SHAP explainer initialized successfully")
            
        except Exception as e:
            self.logger.warning(f"Failed to initialize SHAP explainer: {e}")
            self.explainer = None
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and metadata."""
        return {
            'model_version': self.model_version,
            'is_trained': self.is_trained,
            'feature_count': len(self.feature_names) if self.feature_names else 0,
            'training_metrics': self.training_metrics,
            'has_explainer': self.explainer is not None,
            'threshold': self.threshold
        }