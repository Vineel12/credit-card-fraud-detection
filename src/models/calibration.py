"""Probability calibration: make `fraud_probability` mean what it says.

`scale_pos_weight` makes the model over-predict fraud, so a raw score of 0.8
does not mean an 80% chance. A calibrator, fitted on validation data, maps
raw scores to calibrated probabilities. Both methods are monotonic, so the
ranking of transactions (and therefore PR-AUC) does not change.

Calibrators are stored as plain JSON in the model metadata (no pickles).
"""

from typing import Any, Dict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.isotonic import IsotonicRegression

_EPS = 1e-12
METHODS = ("platt", "isotonic", "none")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _fit_platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Unregularised maximum-likelihood fit of p' = sigmoid(a * z + b).

    Done directly (2 parameters) rather than via LogisticRegression, whose
    regularisation arguments are being renamed across scikit-learn versions.
    """
    y = np.asarray(y, dtype=float)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = params
        t = a * z + b
        # -log-likelihood, computed stably: log(sigmoid(t)) and log(1 - sigmoid(t)) = log(sigmoid(-t))
        loss = -np.sum(y * log_expit(t) + (1 - y) * log_expit(-t))
        residual = expit(t) - y
        return float(loss), np.array([np.sum(residual * z), np.sum(residual)])

    result = minimize(loss_and_grad, x0=np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    return float(result.x[0]), float(result.x[1])


def fit_calibrator(raw_scores: np.ndarray, y_true: np.ndarray, method: str = "platt") -> Dict[str, Any]:
    """Fit a calibrator on (validation) raw scores and labels."""
    if method == "none":
        return {"method": "none"}
    if method == "platt":
        # Logistic regression on the log-odds: p' = sigmoid(a * logit(p) + b).
        a, b = _fit_platt(_logit(raw_scores), y_true)
        return {"method": "platt", "a": a, "b": b}
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(raw_scores, y_true)
        return {
            "method": "isotonic",
            "x": iso.X_thresholds_.tolist(),
            "y": iso.y_thresholds_.tolist(),
        }
    raise ValueError(f"Unknown calibration method {method!r}; choose from {METHODS}")


def apply_calibrator(calibrator: Dict[str, Any] | None, raw_scores: np.ndarray) -> np.ndarray:
    """Map raw model scores to calibrated probabilities (identity when no calibrator)."""
    raw_scores = np.asarray(raw_scores, dtype=float)
    if not calibrator or calibrator["method"] == "none":
        return raw_scores
    if calibrator["method"] == "platt":
        z = calibrator["a"] * _logit(raw_scores) + calibrator["b"]
        return 1.0 / (1.0 + np.exp(-z))
    if calibrator["method"] == "isotonic":
        return np.interp(raw_scores, calibrator["x"], calibrator["y"])
    raise ValueError(f"Unknown calibration method {calibrator['method']!r}")


def calibration_summary(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """How well probabilities match observed fraud rates.

    With 0.17% fraud almost every score is near 0, so equal-width reliability
    bins would be nearly empty above 1%. Instead this reports:
    - Brier score and log loss (lower is better)
    - mean predicted probability vs. observed fraud rate overall
    - the same within score bands (0-1%, 1-10%, 10-50%, 50-100%)
    """
    y_true = np.asarray(y_true, dtype=float)
    probs = np.clip(np.asarray(probs, dtype=float), _EPS, 1 - _EPS)
    bands = []
    for lo, hi in ((0.0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 1.0 + _EPS)):
        mask = (probs >= lo) & (probs < hi)
        if mask.any():
            bands.append(
                {
                    "band": f"{lo:.0%}-{min(hi, 1.0):.0%}",
                    "n": int(mask.sum()),
                    "mean_predicted": float(probs[mask].mean()),
                    "observed_fraud_rate": float(y_true[mask].mean()),
                }
            )
    return {
        "brier": float(np.mean((probs - y_true) ** 2)),
        "log_loss": float(-np.mean(y_true * np.log(probs) + (1 - y_true) * np.log(1 - probs))),
        "mean_predicted": float(probs.mean()),
        "observed_rate": float(y_true.mean()),
        "bands": bands,
    }
