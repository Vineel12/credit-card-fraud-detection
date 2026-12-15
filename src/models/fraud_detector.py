"""Fraud Detection Model Module."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.model_selection import train_test_split

from ..monitoring.drift import build_reference
from ..utils.config import Config
from .calibration import apply_calibrator, calibration_summary, fit_calibrator
from .evaluation import choose_threshold, evaluate, summarize_probabilities
from .features import DEFAULT_FEATURES, LEGACY_FEATURES, build_features, drop_repeated_transactions

# Used when neither FRAUD_THRESHOLD nor the model metadata provide a threshold.
DEFAULT_FRAUD_THRESHOLD = 0.5

# Config fields that describe how the model was trained. Only these are
# written to the metadata file - never secrets, hosts or local paths.
TRAINING_CONFIG_FIELDS = (
    "model_name",
    "model_version",
    "target_column",
    "test_size",
    "val_size",
    "random_state",
)

# XGBoost settings, tuned with Optuna in plan item 2.8 (first used in v2.1; see
# reports/tuning/xgb_tuning.md). Early stopping watches PR-AUC on the validation
# split. v2.0 used: learning_rate 0.05, max_depth 6, subsample/colsample 0.8,
# no extra regularisation, scale_pos_weight sqrt(ratio) ~ 24.
DEFAULT_XGB_PARAMS: Dict[str, Any] = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "n_estimators": 3000,
    "learning_rate": 0.06289642614105269,
    "max_depth": 5,
    "min_child_weight": 0.6696145919186627,
    "subsample": 0.701205601236925,
    "colsample_bytree": 0.8658083624952133,
    "gamma": 0.06700719470634398,
    "reg_lambda": 2.0642849718155034,
    "reg_alpha": 0.012324348615969403,
    "eval_metric": "aucpr",
    "early_stopping_rounds": 100,
    "n_jobs": -1,
}
# Tuned class weight (about ratio ** 0.7 for this dataset's 1:578 imbalance)
TUNED_SCALE_POS_WEIGHT = 84.17835497521904

PathLike = str | Path


class FraudDetector:
    """Fraud detection model with XGBoost and SHAP explainability."""

    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Model components
        self.model: xgb.XGBClassifier | None = None
        self.scaler = None  # only used by legacy (v1.0) models
        self.explainer = None
        self.feature_names: List[str] | None = None

        # Model metadata
        self.is_trained = False
        self.model_version = config.model_version
        self.training_metrics: Dict[str, Any] = {}
        # Settings the loaded model was trained with (split seed and sizes, ...)
        self.training_config: Dict[str, Any] = {}
        # Training-time feature/score distributions for drift monitoring
        self.drift_reference: Dict[str, Any] | None = None
        # Maps raw model scores to calibrated probabilities (None = raw scores)
        self.calibrator: Dict[str, Any] | None = None

        # Decision threshold. FRAUD_THRESHOLD (if set) always wins when a model
        # is loaded; otherwise the value saved with the model is used.
        self.threshold = (
            config.fraud_threshold if config.fraud_threshold is not None else DEFAULT_FRAUD_THRESHOLD
        )

    # ------------------------------------------------------------------ data

    def raw_feature_values(self, df: pd.DataFrame) -> np.ndarray:
        """Unscaled values of the model's features (used for explanations and drift)."""
        return build_features(df)[self.feature_names or DEFAULT_FEATURES].to_numpy(dtype=float)

    def prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """Turn raw transactions into the model's input matrix.

        Never fits anything: the feature list (and, for legacy models, the
        scaler) come from training.
        """
        feature_names = self.feature_names or DEFAULT_FEATURES
        X = build_features(df)[feature_names]
        if self.scaler is not None:
            return self.scaler.transform(X)
        return X.to_numpy(dtype=float)

    def split_data(
        self, df: pd.DataFrame, strategy: str = "random", deduplicate: bool = False
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Train / validation / test split.

        strategy="random": stratified random split (the default).
        strategy="time":   sorted by the `Time` column - train on the earliest
                           transactions, validate on the next, test on the
                           latest. Closer to production, where the model always
                           scores transactions that happen after training.

        deduplicate=True first removes repeated transactions, so no row of one
        split has an identical twin in another. Models up to v2.1 were trained
        without it; it is off by default so their splits can be rebuilt.

        Validation is used for early stopping, calibration and the threshold.
        Test is used exactly once, for the final report.
        """
        target = self.config.target_column
        holdout = self.config.val_size + self.config.test_size
        if deduplicate:
            df = drop_repeated_transactions(df, target)
        if strategy == "time":
            ordered = df.sort_values("Time", kind="stable")
            train_end = int(len(ordered) * (1 - holdout))
            val_end = int(len(ordered) * (1 - self.config.test_size))
            return ordered.iloc[:train_end], ordered.iloc[train_end:val_end], ordered.iloc[val_end:]
        if strategy != "random":
            raise ValueError(f"Unknown split strategy {strategy!r}; use 'random' or 'time'")

        train_df, rest_df = train_test_split(
            df,
            test_size=holdout,
            stratify=df[target],
            random_state=self.config.random_state,
        )
        val_df, test_df = train_test_split(
            rest_df,
            test_size=self.config.test_size / holdout,
            stratify=rest_df[target],
            random_state=self.config.random_state,
        )
        return train_df, val_df, test_df

    # -------------------------------------------------------------- training

    def train(
        self,
        df: pd.DataFrame,
        feature_names: List[str] | None = None,
        xgb_params: Dict[str, Any] | None = None,
        scale_pos_weight: str = "tuned",
        threshold_strategy: str = "f1",
        cost_fn: float = 100.0,
        cost_fp: float = 5.0,
        calibration: str = "none",
        split: str = "random",
        splits: Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
        deduplicate: bool = False,
    ) -> Dict[str, Any]:
        """Train, calibrate and pick the threshold on validation, report on test.

        scale_pos_weight: "tuned" (TUNED_SCALE_POS_WEIGHT), "none" (1.0), "sqrt"
        (sqrt of the class ratio) or "balanced" (the full class ratio). A numeric `scale_pos_weight` inside
        `xgb_params` (e.g. from tuning) takes precedence.
        calibration: "platt", "isotonic" or "none" (see models/calibration.py).
        split: "random" (stratified) or "time" (see split_data).
        splits: ready-made (train, validation, test) frames, used by retraining to
        keep the active model's test set; `df` is then ignored, and `split` and
        `deduplicate` should describe how they were made.
        deduplicate: remove repeated transactions before splitting (see split_data).
        """
        self.logger.info("Starting model training...")
        target = self.config.target_column
        self.feature_names = list(feature_names or DEFAULT_FEATURES)
        self.scaler = None

        if splits is not None:
            # `split` and `deduplicate` still describe how the test set was made,
            # so a later retrain can rebuild exactly the same one.
            train_df, val_df, test_df = splits
        else:
            train_df, val_df, test_df = self.split_data(df, split, deduplicate)
        X_train, y_train = self.prepare_features(train_df), train_df[target].to_numpy()
        X_val, y_val = self.prepare_features(val_df), val_df[target].to_numpy()
        X_test, y_test = self.prepare_features(test_df), test_df[target].to_numpy()

        ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        params = {**DEFAULT_XGB_PARAMS, **(xgb_params or {})}
        if "scale_pos_weight" in params:
            spw = float(params.pop("scale_pos_weight"))
            scale_pos_weight = "params"
        else:
            spw = {
                "tuned": TUNED_SCALE_POS_WEIGHT,
                "none": 1.0,
                "sqrt": float(np.sqrt(ratio)),
                "balanced": float(ratio),
            }[scale_pos_weight]

        self.model = xgb.XGBClassifier(scale_pos_weight=spw, random_state=self.config.random_state, **params)
        self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # Calibration and threshold from validation only
        raw_val = self.model.predict_proba(X_val)[:, 1]
        self.calibrator = fit_calibrator(raw_val, y_val, calibration)
        p_val = apply_calibrator(self.calibrator, raw_val)
        self.threshold = choose_threshold(y_val, p_val, threshold_strategy, cost_fn, cost_fp)

        # Final, one-time evaluation on the untouched test split
        raw_test = self.model.predict_proba(X_test)[:, 1]
        p_test = apply_calibrator(self.calibrator, raw_test)
        self.training_metrics = {
            "validation": evaluate(y_val, p_val, self.threshold, cost_fn, cost_fp),
            "test": evaluate(y_test, p_test, self.threshold, cost_fn, cost_fp),
            "test_probability_range": summarize_probabilities(p_test),
            "best_iteration": int(self.model.best_iteration),
            "scale_pos_weight": {"strategy": scale_pos_weight, "value": spw},
            "threshold_strategy": threshold_strategy,
            "costs": {"missed_fraud": cost_fn, "false_alarm": cost_fp},
            "xgb_params": {**params, "scale_pos_weight": spw},
            "calibration": {
                "method": calibration,
                "test_uncalibrated": calibration_summary(y_test, raw_test),
                "test_calibrated": calibration_summary(y_test, p_test),
            },
            "split_strategy": split,
            "deduplicated": deduplicate,
            "split_sizes": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        }
        self.drift_reference = build_reference(self.raw_feature_values(train_df), self.feature_names, p_val)
        self.training_config = {field: getattr(self.config, field) for field in TRAINING_CONFIG_FIELDS}
        self.is_trained = True
        self._setup_explainer()

        test = self.training_metrics["test"]
        self.logger.info(
            f"Training completed. best_iteration={self.model.best_iteration}, "
            f"threshold={self.threshold:.4f}, test PR-AUC={test['pr_auc']:.4f}, "
            f"precision={test['precision']:.4f}, recall={test['recall']:.4f}"
        )
        return self.training_metrics

    # ------------------------------------------------------------ prediction

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Predict fraud probability for transactions."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")

        X = self.prepare_features(df)
        raw_scores = self._require_model().predict_proba(X)[:, 1]
        fraud_probabilities = apply_calibrator(self.calibrator, raw_scores)
        fraud_predictions = (fraud_probabilities >= self.threshold).astype(int)

        return {
            "predictions": fraud_predictions.tolist(),
            "probabilities": fraud_probabilities.tolist(),
            "threshold": self.threshold,
            "model_version": self.model_version,
        }

    def explain_prediction(self, df: pd.DataFrame, num_features: int = 5) -> List[Dict[str, Any]]:
        """SHAP explanation per row, with the top features by |SHAP value|."""
        if not self.is_trained or self.explainer is None:
            raise ValueError("Model and explainer must be initialized")

        X = self.prepare_features(df)
        raw_values = self.raw_feature_values(df)
        shap_values = self.explainer.shap_values(X)

        explanations = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(shap_values[i]))[:num_features]
            explanations.append(
                {
                    "top_features": [
                        {
                            "feature": self.feature_names[j],
                            "value": float(raw_values[i, j]),
                            "shap_value": float(shap_values[i, j]),
                        }
                        for j in order
                    ],
                    "shap_values": shap_values[i].tolist(),
                    "expected_value": float(np.ravel(self.explainer.expected_value)[0]),
                }
            )
        return explanations

    def get_feature_importance(self) -> List[Tuple[str, float]]:
        """Get feature importance from the trained model."""
        if not self.is_trained:
            raise ValueError("Model must be trained to get feature importance")

        importances = self._require_model().feature_importances_.tolist()
        importance = list(zip(self.feature_names or [], importances, strict=True))
        importance.sort(key=lambda x: x[1], reverse=True)
        return importance

    # ------------------------------------------------------ saving / loading

    def save_model(self, model_dir: PathLike | None = None) -> None:
        """Save the model in XGBoost's native JSON format plus metadata.

        No pickles: they can execute code when loaded and break across
        library versions. The SHAP explainer is rebuilt at load time.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")

        model_dir = Path(model_dir) if model_dir is not None else self.config.models_dir
        model_dir.mkdir(parents=True, exist_ok=True)

        self._require_model().save_model(model_dir / f"model_{self.model_version}.json")

        metadata = {
            "format": "xgboost-json",
            "model_version": self.model_version,
            "feature_names": self.feature_names,
            "fraud_threshold": self.threshold,
            "training_metrics": self.training_metrics,
            "calibration": self.calibrator,
            "drift_reference": self.drift_reference,
            "training_config": {field: getattr(self.config, field) for field in TRAINING_CONFIG_FIELDS},
        }
        with open(model_dir / f"metadata_{self.model_version}.json", "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        self.logger.info(f"Model saved to {model_dir}")

    def load_model(self, model_dir: PathLike | None = None) -> None:
        """Load a model saved by save_model, or a legacy v1.0 joblib model."""
        model_dir = Path(model_dir) if model_dir is not None else self.config.models_dir
        version = self.model_version

        metadata: Dict[str, Any] = {}
        metadata_path = model_dir / f"metadata_{version}.json"
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)

        native_path = model_dir / f"model_{version}.json"
        legacy_path = model_dir / f"model_{version}.joblib"

        if native_path.exists():
            self.model = xgb.XGBClassifier()
            self.model.load_model(native_path)
            self.scaler = None
            self.feature_names = metadata.get("feature_names") or DEFAULT_FEATURES
        elif legacy_path.exists():
            # v1.0 models: pickled XGBoost model + StandardScaler.
            self.logger.warning(
                f"Loading legacy pickled model {legacy_path.name}. Retrain with "
                "`python -m src.train` to switch to the native format."
            )
            self.model = joblib.load(legacy_path)
            self.scaler = joblib.load(model_dir / f"scaler_{version}.joblib")
            self.feature_names = metadata.get("feature_names") or LEGACY_FEATURES
        else:
            raise FileNotFoundError(f"No model files for version {version!r} in {model_dir}")

        self.training_metrics = metadata.get("training_metrics", {})
        self.training_config = metadata.get("training_config", {})
        self.drift_reference = metadata.get("drift_reference")
        self.calibrator = metadata.get("calibration")
        self._resolve_threshold(metadata)
        self._setup_explainer()
        self.is_trained = True
        self.logger.info(f"Model {version} loaded from {model_dir}")

    # --------------------------------------------------------------- helpers

    def _resolve_threshold(self, metadata: Dict[str, Any]) -> None:
        """Pick the decision threshold after loading a model.

        Priority: FRAUD_THRESHOLD env var > threshold saved with the model >
        legacy metadata (old files stored it under 'config') > default.
        """
        if self.config.fraud_threshold is not None:
            self.threshold = self.config.fraud_threshold
            source = "FRAUD_THRESHOLD override"
        elif metadata.get("fraud_threshold") is not None:
            self.threshold = float(metadata["fraud_threshold"])
            source = "model metadata"
        elif metadata.get("config", {}).get("fraud_threshold") is not None:
            self.threshold = float(metadata["config"]["fraud_threshold"])
            source = "legacy model metadata"
        else:
            self.threshold = DEFAULT_FRAUD_THRESHOLD
            source = "default"
        self.logger.info(f"Using fraud threshold {self.threshold} ({source})")

    def _setup_explainer(self) -> None:
        """Build the SHAP TreeExplainer from the model itself.

        Uses the trees' own path statistics, so no background data is needed
        and nothing has to be pickled.
        """
        try:
            self.explainer = shap.TreeExplainer(self.model)
            self.logger.info("SHAP explainer initialized successfully")
        except Exception as e:
            self.logger.warning(f"Failed to initialize SHAP explainer: {e}")
            self.explainer = None

    def _require_model(self) -> xgb.XGBClassifier:
        """The loaded model; raises if there is none (also narrows the type for mypy)."""
        if self.model is None:
            raise ValueError("No model loaded")
        return self.model

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and metadata."""
        return {
            "model_version": self.model_version,
            "is_trained": self.is_trained,
            "feature_count": len(self.feature_names) if self.feature_names else 0,
            "training_metrics": self.training_metrics,
            "has_explainer": self.explainer is not None,
            "threshold": self.threshold,
        }
