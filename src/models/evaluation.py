"""Evaluation helpers suited to heavily imbalanced fraud data.

Accuracy is deliberately not the headline metric: with ~0.17% fraud, a model
that never flags anything is 99.8% accurate.
"""

from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def choose_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    strategy: str = "f1",
    cost_fn: float = 100.0,
    cost_fp: float = 5.0,
) -> float:
    """Pick a decision threshold. Call this on VALIDATION data only.

    strategy="f1":   maximise F1.
    strategy="cost": minimise cost_fn * missed_frauds + cost_fp * false_alarms.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision/recall have one more entry than thresholds; drop the last.
    precision, recall = precision[:-1], recall[:-1]

    if strategy == "f1":
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        return float(thresholds[int(np.argmax(f1))])

    if strategy == "cost":
        # precision = tp / (tp + fp) and recall = tp / n_fraud at each threshold,
        # so tp, fn and fp can be recovered without looping over thresholds.
        n_fraud = int(np.sum(y_true == 1))
        tp = recall * n_fraud
        fn = n_fraud - tp
        fp = np.where(precision > 0, tp / np.maximum(precision, 1e-12) - tp, 0.0)
        costs = cost_fn * fn + cost_fp * fp
        return float(thresholds[int(np.argmin(costs))])

    raise ValueError(f"Unknown threshold strategy: {strategy!r}")


def recall_at_precision(y_true: np.ndarray, y_prob: np.ndarray, min_precision: float) -> float:
    """Highest recall achievable while keeping precision >= min_precision."""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def evaluate(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_fn: float = 100.0,
    cost_fp: float = 5.0,
) -> Dict[str, Any]:
    """Threshold-free and threshold-dependent metrics for one data split."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "recall_at_precision_90": recall_at_precision(y_true, y_prob, 0.90),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "cost": float(cost_fn * fn + cost_fp * fp),
        "n_samples": int(len(y_true)),
        "n_fraud": int(y_true.sum()),
    }


def summarize_probabilities(y_prob: np.ndarray) -> Optional[Dict[str, float]]:
    """Range of predicted probabilities - a quick sanity check on the model."""
    if len(y_prob) == 0:
        return None
    return {
        "min": float(np.min(y_prob)),
        "median": float(np.median(y_prob)),
        "max": float(np.max(y_prob)),
    }
