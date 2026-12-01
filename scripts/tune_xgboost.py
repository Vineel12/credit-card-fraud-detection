"""Plan item 2.8: tune XGBoost hyperparameters with Optuna.

Usage:  python scripts/tune_xgboost.py [--trials 40]
Needs:  pip install -r requirements-ml.txt
Output: reports/tuning/xgb_best_params.json  (pass to: python -m src.train --params <file>)
        reports/tuning/xgb_tuning.md

1. Optuna searches on the standard split: fit on train, early-stop and score
   (PR-AUC) on validation. The test split is never used.
2. Because many trials on one validation split can overfit it, the best
   parameters are then checked with stratified 5-fold CV on train+validation
   against the current defaults (same folds, inner early-stopping split).
   They are only recommended if they win on average AND in at least 4 of 5 folds.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.features import DEFAULT_FEATURES  # noqa: E402
from src.models.fraud_detector import DEFAULT_XGB_PARAMS, FraudDetector  # noqa: E402
from src.utils.config import Config  # noqa: E402

OUT_DIR = ROOT / "reports" / "tuning"


def suggest_params(trial: optuna.Trial, ratio: float) -> dict:
    return {
        **DEFAULT_XGB_PARAMS,
        "n_estimators": 3000,
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, ratio, log=True),
    }


def fit_score(params: dict, X_tr, y_tr, X_ev, y_ev, seed: int):
    model = xgb.XGBClassifier(random_state=seed, **params)
    model.fit(X_tr, y_tr, eval_set=[(X_ev, y_ev)], verbose=False)
    return average_precision_score(y_ev, model.predict_proba(X_ev)[:, 1]), model.best_iteration


def cross_validate(params: dict, X, y, folds: int, seed: int) -> list:
    scores = []
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        X_tr, X_es, y_tr, y_es = train_test_split(
            X[tr], y[tr], test_size=0.2, stratify=y[tr], random_state=seed
        )
        model = xgb.XGBClassifier(random_state=seed, **params)
        model.fit(X_tr, y_tr, eval_set=[(X_es, y_es)], verbose=False)
        scores.append(average_precision_score(y[te], model.predict_proba(X[te])[:, 1]))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "creditcard.csv")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = Config(random_state=args.seed)
    df = pd.read_csv(args.data)
    train_df, val_df, _test_df = FraudDetector(config).split_data(df)  # test deliberately unused
    X_tr, y_tr = train_df[DEFAULT_FEATURES].to_numpy(float), train_df["Class"].to_numpy()
    X_val, y_val = val_df[DEFAULT_FEATURES].to_numpy(float), val_df["Class"].to_numpy()
    ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())
    current = {**DEFAULT_XGB_PARAMS, "scale_pos_weight": float(np.sqrt(ratio))}

    # --- 1. Optuna search on the validation split -------------------------
    baseline_score, baseline_iter = fit_score(current, X_tr, y_tr, X_val, y_val, args.seed)
    print(f"Current params: validation PR-AUC {baseline_score:.4f} (best_iteration {baseline_iter})")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.enqueue_trial(
        {k: current[k] for k in ("max_depth", "learning_rate", "subsample", "colsample_bytree")}
        | {
            "min_child_weight": 1.0,
            "gamma": 0.0,
            "reg_lambda": 1.0,
            "reg_alpha": 1e-3,
            "scale_pos_weight": current["scale_pos_weight"],
        }
    )
    started = time.time()

    def objective(trial):
        score, best_iter = fit_score(suggest_params(trial, ratio), X_tr, y_tr, X_val, y_val, args.seed)
        trial.set_user_attr("best_iteration", best_iter)
        print(f"  trial {trial.number:>3}: validation PR-AUC {score:.4f}", flush=True)
        return score

    study.optimize(objective, n_trials=args.trials)
    best = {**DEFAULT_XGB_PARAMS, "n_estimators": 3000, **study.best_params}
    print(
        f"Best trial #{study.best_trial.number}: validation PR-AUC {study.best_value:.4f} "
        f"({time.time() - started:.0f}s for {args.trials} trials)"
    )

    # --- 2. Check on cross-validation folds the search never saw ---------
    X_dev = np.vstack([X_tr, X_val])
    y_dev = np.concatenate([y_tr, y_val])
    print(f"Cross-validating current vs. tuned ({args.folds} folds)...")
    cv_current = cross_validate(current, X_dev, y_dev, args.folds, args.seed)
    cv_tuned = cross_validate(best, X_dev, y_dev, args.folds, args.seed)
    diff = np.array(cv_tuned) - np.array(cv_current)
    wins = int((diff > 0).sum())
    adopt = bool(diff.mean() > 0 and wins >= args.folds - 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    params_path = OUT_DIR / "xgb_best_params.json"
    params_path.write_text(json.dumps(best, indent=2), encoding="utf-8")

    report = [
        "# XGBoost tuning (plan item 2.8)",
        "",
        f"`scripts/tune_xgboost.py`, {args.trials} Optuna TPE trials (seed {args.seed}). "
        "Objective: PR-AUC on the validation split, with early stopping (patience 100) on the same split. "
        "**The test split was not used.**",
        "",
        "## Search result (validation split)",
        "",
        "| | Validation PR-AUC |",
        "|---|---|",
        f"| Current parameters | {baseline_score:.4f} |",
        f"| Best trial (#{study.best_trial.number}) | {study.best_value:.4f} |",
        "",
        "Best parameters (saved to `reports/tuning/xgb_best_params.json`):",
        "",
        "| Parameter | Current | Tuned |",
        "|---|---|---|",
    ]
    for key in study.best_params:
        report.append(f"| `{key}` | {current.get(key, '-')} | {study.best_params[key]:.4g} |")
    report += [
        "",
        f"## Check: {args.folds}-fold cross-validation on train + validation",
        "",
        "Many trials on one validation split can overfit it, so both parameter sets were re-scored on "
        "CV folds the search never saw (inner 20% split for early stopping).",
        "",
        "| Fold | Current | Tuned | Difference |",
        "|---|---|---|---|",
        *[
            f"| {i} | {c:.4f} | {t:.4f} | {t - c:+.4f} |"
            for i, (c, t) in enumerate(zip(cv_current, cv_tuned, strict=True), 1)
        ],
        f"| **Mean** | **{np.mean(cv_current):.4f}** | **{np.mean(cv_tuned):.4f}** | **{diff.mean():+.4f}** |",
        "",
        f"Tuned parameters win in {wins} of {args.folds} folds. "
        + (
            "**Recommendation: adopt the tuned parameters.**"
            if adopt
            else "**Recommendation: keep the current parameters** - the gain does not hold up across folds."
        ),
        "",
    ]
    (OUT_DIR / "xgb_tuning.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report[-(args.folds + 6) :]))


if __name__ == "__main__":
    main()
