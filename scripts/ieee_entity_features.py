"""Do velocity and aggregate features help? An experiment on IEEE-CIS data.

Usage:  python scripts/ieee_entity_features.py [--data-dir data/raw/ieee]
Output: reports/ieee_entity_features.md

Needs train_transaction.csv and train_identity.csv from
https://www.kaggle.com/c/ieee-fraud-detection/data (accept the competition rules first).

The credit-card dataset behind the API has only anonymous PCA features, so it
cannot answer this question. This experiment is separate: it does not change
the served model.

IEEE-CIS has no customer or merchant ID. The card is approximated by
card1 + addr1 + the day the card was first used (transaction day - D1).
"""

import argparse
import gc
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.entity_features import DAY, entity_key, velocity_features  # noqa: E402
from src.models.evaluation import choose_threshold, evaluate  # noqa: E402

TARGET, TIME, AMOUNT = "isFraud", "TransactionDT", "TransactionAmt"
NOT_FEATURES = {"TransactionID", TARGET, TIME}
VENDOR_FEATURE = re.compile(r"[CDV]\d+")  # counts, time gaps and others built by the data provider
SEED = 42
# Fixed in advance and identical for every variant, so only the features differ.
PARAMS: Dict[str, Any] = {
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "max_depth": 8,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.5,
    "tree_method": "hist",
    "eval_metric": "aucpr",
    "early_stopping_rounds": 100,
    "random_state": SEED,
    "n_jobs": -1,
}


def load(data_dir: Path) -> pd.DataFrame:
    files = [data_dir / "train_transaction.csv", data_dir / "train_identity.csv"]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        sys.exit(
            "Missing: " + ", ".join(missing) + "\nDownload both files from "
            "https://www.kaggle.com/c/ieee-fraud-detection/data (accept the rules first)."
        )
    frames = []
    for path in files:
        columns = pd.read_csv(path, nrows=1000).select_dtypes("float").columns
        frames.append(pd.read_csv(path, dtype=dict.fromkeys(columns, "float32")))
    df = frames[0].merge(frames[1], on="TransactionID", how="left", validate="one_to_one")
    return df.sort_values([TIME, "TransactionID"], ignore_index=True)


def time_split(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Earliest 60% / next 20% / latest 20%. Equal timestamps stay together."""
    first, second = (df[TIME].iloc[int(len(df) * share)] for share in (0.6, 0.8))
    t = df[TIME].to_numpy()
    return {"train": t < first, "val": (t >= first) & (t < second), "test": t >= second}


def add_entities(df: pd.DataFrame) -> pd.DataFrame:
    """Card and email identities. Uses only values known when the payment is made."""
    keys = df[["card1", "addr1"]].assign(first_day=np.floor(df[TIME] / DAY) - df["D1"])
    return pd.DataFrame(
        {
            "card": entity_key(keys, ["card1", "addr1", "first_day"]),
            "card1": entity_key(df, ["card1"]),
            "email": entity_key(df, ["P_emaildomain", "addr1"]),
        }
    )


def encode_categories(df: pd.DataFrame, train: np.ndarray) -> pd.DataFrame:
    """Text columns to integer codes learned from training rows; unseen values become NaN."""
    encoded = {}
    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            continue
        categories = pd.Index(df.loc[train, column].dropna().unique()).sort_values()
        codes = categories.get_indexer(df[column]).astype("float32")  # -1: missing or unseen
        encoded[column] = np.where(codes < 0, np.nan, codes).astype("float32")
    return df.assign(**encoded)


def fit_and_score(
    x: pd.DataFrame, y: np.ndarray, split: Dict[str, np.ndarray], params: Dict[str, Any]
) -> Dict[str, Any]:
    model = xgb.XGBClassifier(**params)
    model.fit(
        x[split["train"]], y[split["train"]], eval_set=[(x[split["val"]], y[split["val"]])], verbose=False
    )
    val_prob = model.predict_proba(x[split["val"]])[:, 1]
    test_prob = model.predict_proba(x[split["test"]])[:, 1]
    threshold = choose_threshold(y[split["val"]], val_prob)
    gain = pd.Series(model.get_booster().get_score(importance_type="total_gain"))
    return {
        "n_features": x.shape[1],
        "trees": model.best_iteration + 1,
        "val": evaluate(y[split["val"]], val_prob, threshold),
        "test": evaluate(y[split["test"]], test_prob, threshold),
        "test_prob": test_prob,
        "gain": (gain / gain.sum()).sort_values(ascending=False),
    }


def bootstrap_gain(
    y: np.ndarray, base: np.ndarray, other: np.ndarray, groups: np.ndarray, rounds: int = 300
) -> tuple[float, float]:
    """95% interval for the PR-AUC difference, resampling whole cards.

    Payments on one card are not independent (frauds come in runs), so resampling
    single rows would make the interval look too narrow.
    """
    rng = np.random.default_rng(SEED)
    _, codes = np.unique(groups, return_inverse=True)
    gains = []
    for _ in range(rounds):
        w = rng.poisson(1.0, codes.max() + 1)[codes]
        if w[y == 1].sum() == 0:
            continue
        gains.append(
            average_precision_score(y, other, sample_weight=w)
            - average_precision_score(y, base, sample_weight=w)
        )
    low, high = np.percentile(gains, [2.5, 97.5])
    return float(low), float(high)


def run(df: pd.DataFrame, params: Dict[str, Any], rounds: int = 300) -> str:
    """Train all variants and return the report as Markdown."""
    split = time_split(df)
    y = df[TARGET].to_numpy()
    entities = add_entities(df)
    history = {
        name: velocity_features(entities[name], df[TIME], df[AMOUNT], prefix=f"{name}_") for name in entities
    }
    base = encode_categories(df.drop(columns=list(NOT_FEATURES)), split["train"])
    raw = base[[c for c in base.columns if not VENDOR_FEATURE.fullmatch(c)]]
    # name: (columns to start from, histories to add, variant to compare with)
    variants: Dict[str, tuple[pd.DataFrame, List[str], str | None]] = {
        "Original columns": (base, [], None),
        "+ card history": (base, ["card"], "Original columns"),
        "+ card, card1 and email history": (base, list(history), "Original columns"),
        "Raw payment columns": (raw, [], None),
        "Raw + card, card1 and email history": (raw, list(history), "Raw payment columns"),
    }
    results: Dict[str, Dict[str, Any]] = {}
    for name, (start, used, _) in variants.items():
        x = pd.concat([start, *(history[u] for u in used)], axis=1)
        results[name] = fit_and_score(x, y, split, params)
        r = results[name]
        print(
            f"{name}: val PR-AUC {r['val']['pr_auc']:.4f}, test PR-AUC {r['test']['pr_auc']:.4f}", flush=True
        )
        del x
        gc.collect()

    test = split["test"]
    card = entities["card"]
    # Rows without a card key each count as their own card.
    own = pd.Series(-1 - np.arange(len(df)), index=df.index)
    groups = card.astype("float64").fillna(own).to_numpy()[test]
    seen = float((history["card"]["card_count_prior"][test] > 0).mean())

    lines: List[str] = [
        "# Velocity and aggregate features on IEEE-CIS",
        "",
        "`scripts/ieee_entity_features.py`. This experiment is separate from the served model. All variants use the "
        "same time split and the same XGBoost settings, fixed in advance; only the features differ. Early "
        "stopping and the F1 threshold use validation.",
        "",
        "The data has no customer or merchant ID. `card` is an approximation: card1 + addr1 + the day "
        "the card was first used. Every history feature uses strictly earlier transactions only.",
        "",
        "| Split | Days covered | Transactions | Frauds | Fraud rate |",
        "|---|---|---|---|---|",
    ]
    for name, mask in split.items():
        days = df.loc[mask, TIME] / DAY
        lines.append(
            f"| {name} | {days.min():.0f}–{days.max():.0f} | {mask.sum():,} | {y[mask].sum():,} | {y[mask].mean():.2%} |"
        )
    lines += [
        "",
        f"{seen:.0%} of test transactions have at least one earlier transaction on the same `card`.",
        "",
        "## Results",
        "",
        "| Features | Columns | Trees | Val PR-AUC | Test PR-AUC | Gain (95% CI) | Test ROC-AUC | Precision "
        "| Recall | Recall @ precision >= 0.9 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        gain = "–"
        compare_with = variants[name][2]
        if compare_with is not None:
            reference = results[compare_with]
            low, high = bootstrap_gain(y[test], reference["test_prob"], r["test_prob"], groups, rounds)
            gain = f"{r['test']['pr_auc'] - reference['test']['pr_auc']:+.4f} ({low:+.4f} to {high:+.4f})"
        t = r["test"]
        lines.append(
            f"| {name} | {r['n_features']} | {r['trees']} | {r['val']['pr_auc']:.4f} | {t['pr_auc']:.4f} | {gain} "
            f"| {t['roc_auc']:.4f} | {t['precision']:.3f} | {t['recall']:.3f} | {t['recall_at_precision_90']:.3f} |"
        )
    best = max(results, key=lambda n: results[n]["val"]["pr_auc"])
    lines += [
        "",
        "`Raw payment columns` leaves out the C, D and V columns: counts, time gaps and other features the "
        "data provider had already built. Gains are measured against the variant without history in the same "
        "group. The raw group was added after the first three results were known, to find out why history "
        "did not help there, so treat it as exploratory.",
        "",
        f"Best on validation: **{best}**. The intervals resample whole cards, because payments on one card "
        "are not independent. They do not cover the variation from retraining.",
        "",
        "## Most useful features (raw columns + history, share of total gain)",
        "",
        "| Feature | Share |",
        "|---|---|",
    ]
    largest = results["Raw + card, card1 and email history"]["gain"].head(15)
    lines += [f"| `{feature}` | {share:.1%} |" for feature, share in largest.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Velocity/aggregate feature experiment on IEEE-CIS")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "ieee")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "ieee_entity_features.md")
    args = parser.parse_args()
    report = run(load(args.data_dir), PARAMS)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
