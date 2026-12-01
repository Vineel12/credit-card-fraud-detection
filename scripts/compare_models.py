"""Plan item 2.7: compare model families with stratified 5-fold cross-validation.

Usage:  python scripts/compare_models.py [--folds 5] [--models xgboost,lightgbm,...]
Needs:  pip install -r requirements-ml.txt
Output: reports/model_comparison.md

Only the train + validation part of the standard split is used; the test
split stays untouched for the final report. Boosted models early-stop on an
inner 20% split of each training fold, so no model sees the fold it is scored on.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.evaluation import recall_at_precision  # noqa: E402
from src.models.features import DEFAULT_FEATURES  # noqa: E402
from src.models.fraud_detector import DEFAULT_XGB_PARAMS, FraudDetector  # noqa: E402
from src.utils.config import Config  # noqa: E402

warnings.filterwarnings("ignore")


def _inner_split(X, y, seed):
    """80/20 split of a training fold; the 20% is only used for early stopping."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)


def fit_logistic(X, y, spw, seed):
    model = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed)
    )
    return model.fit(X, y), None


def fit_random_forest(X, y, spw, seed):
    model = RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
    )
    return model.fit(X, y), None


def fit_xgboost(X, y, spw, seed):
    import xgboost as xgb

    X_tr, X_es, y_tr, y_es = _inner_split(X, y, seed)
    model = xgb.XGBClassifier(scale_pos_weight=spw, random_state=seed, **DEFAULT_XGB_PARAMS)
    model.fit(X_tr, y_tr, eval_set=[(X_es, y_es)], verbose=False)
    return model, model.best_iteration


def fit_lightgbm(X, y, spw, seed):
    import lightgbm as lgb

    X_tr, X_es, y_tr, y_es = _inner_split(X, y, seed)
    # Regularised settings: with LightGBM's defaults (no L2 penalty) plus heavy
    # class weighting, training collapsed (validation PR-AUC 0.13). These were
    # picked from a handful of configurations on the validation split, which is
    # part of the CV data - a slight advantage for LightGBM in this comparison.
    model = lgb.LGBMClassifier(
        n_estimators=4000,
        learning_rate=0.02,
        num_leaves=31,
        reg_lambda=5.0,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
        # Track PR-AUC only. By default LightGBM also tracks binary log loss and
        # early stopping fires on *any* metric; with scale_pos_weight the log loss
        # worsens immediately, which stopped training after 1 tree.
        metric="average_precision",
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_es, y_es)],
        callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)],
    )
    return model, model.best_iteration_


def fit_catboost(X, y, spw, seed):
    from catboost import CatBoostClassifier

    X_tr, X_es, y_tr, y_es = _inner_split(X, y, seed)
    model = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.05,
        depth=6,
        scale_pos_weight=spw,
        eval_metric="PRAUC",
        early_stopping_rounds=100,
        random_seed=seed,
        verbose=False,
        thread_count=-1,
        allow_writing_files=False,
    )
    model.fit(X_tr, y_tr, eval_set=(X_es, y_es))
    return model, model.get_best_iteration()


MODELS = {
    "logistic_regression": fit_logistic,
    "random_forest": fit_random_forest,
    "xgboost": fit_xgboost,
    "lightgbm": fit_lightgbm,
    "catboost": fit_catboost,
}


def best_f1(y, p):
    precision, recall, _ = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(f1.max())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "creditcard.csv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = Config(random_state=args.seed)
    df = pd.read_csv(args.data)
    train_df, val_df, _test_df = FraudDetector(config).split_data(df)  # test deliberately unused
    dev = pd.concat([train_df, val_df])
    X = dev[DEFAULT_FEATURES].to_numpy(dtype=float)
    y = dev[config.target_column].to_numpy()
    spw = float(np.sqrt((y == 0).sum() / (y == 1).sum()))
    print(
        f"Dev set: {len(y):,} rows, {int(y.sum())} frauds; {args.folds}-fold CV; scale_pos_weight={spw:.1f}"
    )

    rows = []
    folds = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for name in args.models.split(","):
        for fold, (tr, te) in enumerate(folds.split(X, y), start=1):
            start = time.perf_counter()
            model, best_iter = MODELS[name](X[tr], y[tr], spw, args.seed)
            seconds = time.perf_counter() - start
            p = model.predict_proba(X[te])[:, 1]
            rows.append(
                {
                    "model": name,
                    "fold": fold,
                    "pr_auc": average_precision_score(y[te], p),
                    "roc_auc": roc_auc_score(y[te], p),
                    "recall_at_p90": recall_at_precision(y[te], p, 0.9),
                    "best_f1": best_f1(y[te], p),
                    "fit_seconds": seconds,
                    "best_iteration": best_iter,
                }
            )
            print(f"  {name:<20} fold {fold}: PR-AUC {rows[-1]['pr_auc']:.4f}  ({seconds:.0f}s)", flush=True)

    results = pd.DataFrame(rows)
    write_report(results, args, len(y), int(y.sum()), spw)


def write_report(results: pd.DataFrame, args, n_rows: int, n_fraud: int, spw: float) -> None:
    summary = (
        results.groupby("model")
        .agg(
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            roc_auc=("roc_auc", "mean"),
            recall_at_p90=("recall_at_p90", "mean"),
            best_f1=("best_f1", "mean"),
            fit_seconds=("fit_seconds", "mean"),
        )
        .sort_values("pr_auc_mean", ascending=False)
    )

    pivot = results.pivot(index="fold", columns="model", values="pr_auc")
    lines = [
        "# Model comparison (plan item 2.7)",
        "",
        f"`scripts/compare_models.py`. Data: train + validation part of the standard split ({n_rows:,} rows, "
        f"{n_fraud} frauds); **the test split was not used**. Stratified {args.folds}-fold CV, seed {args.seed}. "
        f"Features: V1-V28 + Amount. Class weighting: `scale_pos_weight={spw:.1f}` "
        "(boosted models) or `class_weight=balanced` (logistic regression, random forest). Boosted models "
        "early-stop on an inner 20% split of each training fold.",
        "",
        "| Model | PR-AUC (mean ± std) | ROC-AUC | Recall @ P>=0.9 | Best F1 | Fit time / fold |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in summary.iterrows():
        lines.append(
            f"| {name} | **{r.pr_auc_mean:.4f}** ± {r.pr_auc_std:.4f} | {r.roc_auc:.4f} | "
            f"{r.recall_at_p90:.4f} | {r.best_f1:.4f} | {r.fit_seconds:.0f} s |"
        )

    if "xgboost" in pivot:
        lines += [
            "",
            "**Paired difference in PR-AUC vs. XGBoost** (same folds; positive = better than XGBoost):",
            "",
            "| Model | Mean difference | Folds better / worse |",
            "|---|---|---|",
        ]
        for name in pivot.columns.drop("xgboost"):
            diff = pivot[name] - pivot["xgboost"]
            lines.append(
                f"| {name} | {diff.mean():+.4f} (± {diff.std():.4f}) | {(diff > 0).sum()} / {(diff < 0).sum()} |"
            )

    lines += [
        "",
        "Per-fold PR-AUC:",
        "",
        "| Fold | " + " | ".join(pivot.columns) + " |",
        "|---" * (len(pivot.columns) + 1) + "|",
    ]
    lines += [f"| {fold} | " + " | ".join(f"{v:.4f}" for v in row) + " |" for fold, row in pivot.iterrows()]
    lines.append("")
    out = ROOT / "reports" / "model_comparison.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[: len(summary) + 8]))
    print(f"\nWrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
