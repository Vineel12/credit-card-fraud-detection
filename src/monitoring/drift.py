"""Data drift detection with the Population Stability Index (PSI).

At training time, each feature (and the model score) is split into quantile
bins and the share of training rows per bin is stored with the model. At
serving time the same bins are filled with a rolling window of recent
requests and compared:

    PSI = sum((actual% - expected%) * ln(actual% / expected%))

Rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.
"""

import threading
from collections import deque
from typing import Any, Deque, Dict, List

import numpy as np

DEFAULT_BINS = 10
_EPS = 1e-4  # avoids log(0) for empty bins


def _bin_edges(values: np.ndarray, n_bins: int) -> List[float]:
    """Inner quantile edges; duplicates removed (e.g. many identical scores)."""
    quantiles = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
    return sorted({float(q) for q in quantiles})


def _proportions(values: np.ndarray, edges: List[float]) -> np.ndarray:
    """Share of values per bin; bins are (-inf, e0], (e0, e1], ..., (e_last, inf)."""
    idx = np.searchsorted(np.asarray(edges), values, side="left")
    counts = np.bincount(idx, minlength=len(edges) + 1)
    return counts / max(len(values), 1)


def _distribution(values: np.ndarray, n_bins: int) -> Dict[str, List[float]]:
    edges = _bin_edges(values, n_bins)
    return {"edges": edges, "expected": _proportions(values, edges).tolist()}


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    actual = np.clip(np.asarray(actual, dtype=float), _EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def build_reference(
    features: np.ndarray, feature_names: List[str], scores: np.ndarray, n_bins: int = DEFAULT_BINS
) -> Dict[str, Any]:
    """Reference distributions to save with the model (JSON-serialisable)."""
    return {
        "n_bins": n_bins,
        "features": {name: _distribution(features[:, i], n_bins) for i, name in enumerate(feature_names)},
        "score": _distribution(scores, n_bins),
    }


class DriftMonitor:
    """Keeps the last `window_size` requests and computes PSI against the reference.

    Thread-safe: prediction routes run in FastAPI's thread pool.
    """

    def __init__(self, reference: Dict[str, Any], window_size: int = 1000):
        self.reference = reference
        self.feature_names: List[str] = list(reference["features"])
        self._rows: Deque[np.ndarray] = deque(maxlen=window_size)
        self._scores: Deque[float] = deque(maxlen=window_size)
        self._lock = threading.Lock()

    def observe(self, features: np.ndarray, scores: np.ndarray) -> None:
        """Record a batch of scored requests (rows in reference feature order)."""
        with self._lock:
            self._rows.extend(np.asarray(features, dtype=float))
            self._scores.extend(np.asarray(scores, dtype=float).tolist())

    @property
    def n_samples(self) -> int:
        return len(self._scores)

    def compute(self) -> Dict[str, Any]:
        """PSI per feature and for the score over the current window."""
        with self._lock:
            if not self._scores:
                return {"n_samples": 0, "features": {}, "score": None}
            rows = np.vstack(list(self._rows))
            scores = np.asarray(self._scores)

        features = {}
        for i, name in enumerate(self.feature_names):
            ref = self.reference["features"][name]
            features[name] = psi(ref["expected"], _proportions(rows[:, i], ref["edges"]))

        ref_score = self.reference["score"]
        return {
            "n_samples": len(scores),
            "features": features,
            "score": psi(ref_score["expected"], _proportions(scores, ref_score["edges"])),
        }
