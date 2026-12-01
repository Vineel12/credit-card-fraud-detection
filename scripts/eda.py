"""Regenerate the exploratory-analysis charts in docs/eda/.

Usage:  python scripts/eda.py [--data data/raw/creditcard.csv] [--model-version v2.1]

Charts:
  correlation_heatmap.png   Pearson correlations of all raw columns
  pca_projection.png        2D PCA of standardised features, fraud drawn on top
  amount_by_class.png       Transaction amount distribution, fraud vs. legitimate
  shap_importance.png       Mean |SHAP value| per feature for the trained model
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.fraud_detector import FraudDetector  # noqa: E402
from src.utils.config import Config  # noqa: E402

OUT = ROOT / "docs" / "eda"
LEGIT_COLOR, FRAUD_COLOR = "#3b7dbf", "#d62728"


def correlation_heatmap(df: pd.DataFrame) -> None:
    corr = df.drop(columns="Class").corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.set_title("Correlation heatmap (raw columns)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.text(
        0.01,
        0.01,
        "V1-V28 are PCA components, so they are uncorrelated with each other by construction.",
        fontsize=8,
        color="gray",
    )
    _save(fig, "correlation_heatmap.png")


def pca_projection(df: pd.DataFrame, seed: int) -> None:
    fraud = df[df.Class == 1]
    legit = df[df.Class == 0].sample(20_000, random_state=seed)
    sample = pd.concat([legit, fraud])
    X = StandardScaler().fit_transform(sample.drop(columns=["Class", "Time"]))
    pca = PCA(n_components=2, random_state=seed).fit(X)
    xy = pca.transform(X)
    is_fraud = sample.Class.to_numpy() == 1

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        *xy[~is_fraud].T, s=3, alpha=0.3, color=LEGIT_COLOR, label=f"legitimate (sample of {len(legit):,})"
    )
    ax.scatter(*xy[is_fraud].T, s=10, alpha=0.8, color=FRAUD_COLOR, label=f"fraud (all {len(fraud)})")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} of variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} of variance)")
    ax.set_title("PCA projection of standardised features")
    ax.legend(loc="upper right", markerscale=2)
    _save(fig, "pca_projection.png")


def amount_by_class(df: pd.DataFrame) -> None:
    bins = np.logspace(-1, np.log10(df.Amount.max() + 1), 50)
    fig, ax = plt.subplots(figsize=(8, 5))
    for cls, color, label in ((0, LEGIT_COLOR, "legitimate"), (1, FRAUD_COLOR, "fraud")):
        amounts = df.loc[df.Class == cls, "Amount"] + 0.1  # +0.1 so zero amounts show on a log axis
        # weights -> each bar is the share of that class's transactions (comparable across classes;
        # density=True would inflate the narrow bins of a log axis)
        ax.hist(
            amounts,
            bins=bins,
            weights=np.full(len(amounts), 1 / len(amounts)),
            alpha=0.55,
            color=color,
            label=f"{label} (median {amounts.median() - 0.1:.2f}, zero-amount {(amounts < 0.11).mean():.1%})",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Transaction amount + 0.1 (log scale)")
    ax.set_ylabel("Share of transactions in class")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Transaction amount by class")
    ax.legend()
    _save(fig, "amount_by_class.png")


def shap_importance(df: pd.DataFrame, model_version: str, seed: int) -> None:
    config = Config(model_version=model_version)
    detector = FraudDetector(config)
    try:
        detector.load_model()
    except FileNotFoundError:
        print(f"  skipped shap_importance.png: no model {model_version} (run `python -m src.train`)")
        return

    sample = pd.concat([df[df.Class == 1], df[df.Class == 0].sample(5_000, random_state=seed)])
    shap_values = detector.explainer.shap_values(detector.prepare_features(sample))
    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=detector.feature_names)
    top = importance.sort_values().tail(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color=LEGIT_COLOR)
    ax.set_xlabel("Mean |SHAP value| (impact on the log-odds of fraud)")
    ax.set_title(f"Top 15 features, model {model_version}")
    fig.text(
        0.01,
        0.01,
        f"Computed on all {int(sample.Class.sum())} frauds + 5,000 legitimate transactions.",
        fontsize=8,
        color="gray",
    )
    _save(fig, "shap_importance.png")


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)
    print(f"  wrote docs/eda/{name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "creditcard.csv")
    parser.add_argument("--model-version", default="v2.1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)
    print(f"Loaded {len(df):,} rows ({int(df.Class.sum())} frauds)")
    correlation_heatmap(df)
    pca_projection(df, args.seed)
    amount_by_class(df)
    shap_importance(df, args.model_version, args.seed)


if __name__ == "__main__":
    main()
