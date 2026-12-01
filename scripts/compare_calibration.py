"""Plan item 2.9: choose a calibration method without touching the test split.

Usage:  python scripts/compare_calibration.py [--params reports/tuning/xgb_best_params.json]
Output: reports/calibration_comparison.md

The model is trained on the train split (early stopping on validation). The
validation split is then cut in half 10 times (stratified): each calibrator is
fitted on one half and scored on the other. Lower log loss / Brier = better.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.calibration import apply_calibrator, calibration_summary, fit_calibrator  # noqa: E402
from src.models.features import DEFAULT_FEATURES  # noqa: E402
from src.models.fraud_detector import DEFAULT_XGB_PARAMS, FraudDetector  # noqa: E402
from src.utils.config import Config  # noqa: E402

METHODS = ("none", "platt", "isotonic")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "creditcard.csv")
    parser.add_argument("--params", type=Path, help="XGBoost params JSON (default: current defaults)")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = Config(random_state=args.seed)
    train_df, val_df, _test_df = FraudDetector(config).split_data(pd.read_csv(args.data))  # test unused
    X_tr, y_tr = train_df[DEFAULT_FEATURES].to_numpy(float), train_df["Class"].to_numpy()
    X_val, y_val = val_df[DEFAULT_FEATURES].to_numpy(float), val_df["Class"].to_numpy()

    params = {**DEFAULT_XGB_PARAMS, "scale_pos_weight": float(np.sqrt((y_tr == 0).sum() / (y_tr == 1).sum()))}
    if args.params:
        params.update(json.loads(args.params.read_text(encoding="utf-8")))
    model = xgb.XGBClassifier(random_state=args.seed, **params).fit(
        X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False
    )
    raw_val = model.predict_proba(X_val)[:, 1]

    scores = {m: {"log_loss": [], "brier": [], "mean_gap": []} for m in METHODS}
    splitter = StratifiedShuffleSplit(n_splits=args.repeats, test_size=0.5, random_state=args.seed)
    for fit_idx, eval_idx in splitter.split(raw_val, y_val):
        for method in METHODS:
            calibrator = fit_calibrator(raw_val[fit_idx], y_val[fit_idx], method)
            s = calibration_summary(y_val[eval_idx], apply_calibrator(calibrator, raw_val[eval_idx]))
            scores[method]["log_loss"].append(s["log_loss"])
            scores[method]["brier"].append(s["brier"])
            scores[method]["mean_gap"].append(abs(s["mean_predicted"] - s["observed_rate"]))

    best = min(("platt", "isotonic"), key=lambda m: np.mean(scores[m]["log_loss"]))
    lines = [
        "# Calibration comparison (plan item 2.9)",
        "",
        f"`scripts/compare_calibration.py`. Model trained on the train split "
        f"({'tuned params' if args.params else 'current default params'}). The validation split "
        f"({len(y_val):,} rows, {int(y_val.sum())} frauds) was halved {args.repeats} times (stratified): "
        "each calibrator was fitted on one half and scored on the other. **The test split was not used.**",
        "",
        "| Method | Log loss (mean ± std) | Brier score | abs(mean predicted - observed rate) |",
        "|---|---|---|---|",
    ]
    for m in METHODS:
        ll, br, gap = (np.array(scores[m][k]) for k in ("log_loss", "brier", "mean_gap"))
        lines.append(f"| {m} | {ll.mean():.5f} ± {ll.std():.5f} | {br.mean():.6f} | {gap.mean():.5f} |")
    lines += ["", f"**Chosen: `{best}`** (lower held-out log loss of the two calibrators).", ""]
    out = ROOT / "reports" / "calibration_comparison.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
