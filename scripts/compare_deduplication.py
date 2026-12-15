"""What do repeated transactions do to the test score, and to the model?

Usage:  python scripts/compare_deduplication.py [--seeds 10]
Output: reports/deduplication.md

For each random split:
- "Old procedure": split everything, as up to v2.1. Some test rows have an
  identical twin in training, so its own test score is too optimistic.
- "Repeats removed": remove repeats first, then split (the new procedure).
- "Repeats in training": the same clean validation and test rows, but the
  training rows' repeats are put back. This isolates the effect on the model.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.features import DEFAULT_FEATURES, drop_repeated_transactions  # noqa: E402
from src.models.fraud_detector import FraudDetector  # noqa: E402
from src.utils.config import Config  # noqa: E402

KEY = [*DEFAULT_FEATURES, "Class"]
METRICS = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "precision": "Precision", "recall": "Recall"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Effect of repeated transactions")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "creditcard.csv")
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    df = pd.read_csv(args.data)
    unique = drop_repeated_transactions(df)

    rows = []
    for seed in range(args.seeds):

        def fit(splits: tuple, seed: int = seed) -> dict:
            detector = FraudDetector(Config(random_state=seed))
            return detector.train(df, calibration="platt", splits=splits)["test"]

        detector = FraudDetector(Config(random_state=seed))
        old = detector.split_data(df)
        train, val, test = detector.split_data(df, deduplicate=True)
        with_repeats = df.merge(train[KEY], on=KEY)  # every copy of every training row
        results = {
            "old": fit(old),
            "removed": fit((train, val, test)),
            "in_training": fit((with_repeats, val, test)),
        }
        rows.append({(name, m): r[m] for name, r in results.items() for m in METRICS})
        print(seed, {name: round(r["pr_auc"], 4) for name, r in results.items()}, flush=True)

    t = pd.DataFrame(rows)

    def cell(values: pd.Series) -> str:
        return f"{values.mean():.3f} ± {values.std():.3f}"

    diff = t[("removed", "pr_auc")] - t[("in_training", "pr_auc")]
    error = diff.std() / np.sqrt(len(diff))
    lines = [
        "# Effect of repeated transactions",
        "",
        "`scripts/compare_deduplication.py`. The model never sees `Time`, so rows with the same V1-V28, Amount "
        "and label are the same example to it, even at different times.",
        "",
        f"- {len(df):,} rows, of which {len(df) - len(unique):,} repeat an earlier row "
        f"({int(df.Class.sum() - unique.Class.sum())} of them fraud). Only {int(df.duplicated().sum()):,} of those "
        "also have the same `Time`.",
        f"- {len(unique):,} rows and {int(unique.Class.sum())} frauds remain.",
        "",
        f"Test results over {args.seeds} random splits (mean ± standard deviation), v2.1 settings:",
        "",
        "| Metric | Old procedure (its own test rows) | Repeats removed | Repeats in training, same clean test rows |",
        "|---|---|---|---|",
        *[
            f"| {label} | {cell(t[('old', m)])} | **{cell(t[('removed', m)])}** | {cell(t[('in_training', m)])} |"
            for m, label in METRICS.items()
        ],
        "",
        f"Effect on the model itself (last two columns, same test rows): PR-AUC {diff.mean():+.4f} ± {error:.4f} "
        f"(standard error) from removing the repeats; higher in {int((diff > 0).sum())} of {len(diff)} splits. "
        "The splits share data, so the standard error is too small if anything.",
        "",
    ]
    out = ROOT / "reports" / "deduplication.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
