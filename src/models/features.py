"""Feature definitions shared by training and serving.

The API receives the raw dataset columns (Time, V1..V28, Amount). The model's
own feature list is saved in its metadata, so old and new models can coexist.
"""

from typing import List

import pandas as pd

PCA_COLUMNS: List[str] = [f"V{i}" for i in range(1, 29)]

# Feature list of the original v1.0 model (trained on standard-scaled inputs).
LEGACY_FEATURES: List[str] = ["Time", *PCA_COLUMNS, "Amount"]

# Default feature list for new models. `Time` is excluded on purpose: it is
# "seconds since the first transaction in the dataset", which has no meaning
# for a live transaction. Keeping it, or deriving hour_of_day from it, changed
# validation PR-AUC by <0.01 (noise) - see reports/phase2_experiment.md.
# log(Amount) is not added: tree models are unaffected by monotonic transforms.
DEFAULT_FEATURES: List[str] = [*PCA_COLUMNS, "Amount"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive model features from raw input columns.

    Currently the model uses raw columns only; this is the single place to
    add engineered features so training and serving stay in sync.
    """
    return df.copy()


def drop_repeated_transactions(df: pd.DataFrame, target: str = "Class") -> pd.DataFrame:
    """Keep the first of each group of rows with identical features and label.

    `Time` is ignored on purpose: the model never sees it, so two rows that differ
    only in `Time` are the same example. Left in, such twins can land in both the
    training and test splits and make the test score look better than it is.
    """
    return df.drop_duplicates(subset=[*DEFAULT_FEATURES, target], keep="first")
