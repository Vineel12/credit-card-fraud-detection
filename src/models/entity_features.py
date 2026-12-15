"""Velocity and aggregate features per entity (card, device, email...).

Every feature for a transaction uses only transactions of the same entity that
happened STRICTLY EARLIER. Transactions with the same timestamp never see each
other. That makes the features safe to compute before a time-based split: no
row can learn anything from its own future.
"""

from typing import Dict, Sequence

import numpy as np
import pandas as pd

HOUR = 3600
DAY = 24 * HOUR
DEFAULT_WINDOWS: Dict[str, int] = {"1h": HOUR, "24h": DAY, "7d": 7 * DAY}


def entity_key(df: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Integer ID for each distinct combination; <NA> if any part is missing."""
    complete = df[list(columns)].notna().all(axis=1)
    codes = df.loc[complete].groupby(list(columns), sort=False, observed=True).ngroup()
    return codes.reindex(df.index).astype("Int64")


def velocity_features(
    entity: pd.Series,
    time: pd.Series,
    amount: pd.Series,
    prefix: str,
    windows: Dict[str, int] | None = None,
) -> pd.DataFrame:
    """History of each row's entity just before that row, in the input row order.

    entity: integer codes, missing values allowed (their features are all NaN).
    time:   seconds, as integers. Rows may be in any order.

    Windows cover [t - window, t). Columns, each starting with `prefix`:
    count_prior, count_<w>, amount_sum_<w>, seconds_since_last, amount_mean_prior,
    amount_std_prior, amount_to_mean.
    """
    windows = DEFAULT_WINDOWS if windows is None else windows
    known = entity.notna().to_numpy()
    codes = entity[known].to_numpy(dtype=np.int64)
    t = time.to_numpy()[known].astype(np.int64)
    a = amount.to_numpy(dtype=np.float64)[known]
    n = len(codes)

    features: Dict[str, np.ndarray] = {}
    if n:
        t = t - t.min()
        # One sortable number per (entity, time). The gap between entities is wider
        # than any window, so a window can never reach into the previous entity.
        span = int(t.max()) + max(windows.values(), default=0) + 1
        key = codes * span + t
        order = np.argsort(key, kind="stable")
        sorted_key, sorted_t, sorted_a = key[order], t[order], a[order]
        sums = np.concatenate([[0.0], np.cumsum(sorted_a)])
        squares = np.concatenate([[0.0], np.cumsum(sorted_a**2)])

        end = np.searchsorted(sorted_key, key, side="left")  # first row NOT strictly earlier
        start = np.searchsorted(sorted_key, codes * span, side="left")
        count = end - start
        has_history = count > 0

        for label, seconds in windows.items():
            since = np.searchsorted(sorted_key, codes * span + np.maximum(t - seconds, 0), side="left")
            features[f"count_{label}"] = end - since
            features[f"amount_sum_{label}"] = np.where(end > since, sums[end] - sums[since], 0.0)

        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(has_history, (sums[end] - sums[start]) / count, np.nan)
            variance = np.where(count > 1, (squares[end] - squares[start]) / count - mean**2, np.nan)
            ratio = np.where(mean > 0, a / mean, np.nan)
        features["count_prior"] = count
        features["seconds_since_last"] = np.where(has_history, t - sorted_t[np.maximum(end - 1, 0)], np.nan)
        features["amount_mean_prior"] = mean
        features["amount_std_prior"] = np.sqrt(np.maximum(variance, 0.0))
        features["amount_to_mean"] = ratio
    else:
        names = [f"{kind}_{label}" for label in windows for kind in ("count", "amount_sum")]
        names += ["count_prior", "seconds_since_last", "amount_mean_prior", "amount_std_prior"]
        features = {name: np.empty(0) for name in [*names, "amount_to_mean"]}

    out = pd.DataFrame(
        np.nan, index=entity.index, columns=[f"{prefix}{f}" for f in features], dtype="float32"
    )
    for name, values in features.items():
        column = np.full(len(entity), np.nan, dtype="float32")
        column[known] = values
        out[f"{prefix}{name}"] = column
    return out
