"""Phase 2 experiment: compare training setups on a VALIDATION split only.

Usage: python scripts/experiment_training_setup.py data/raw/creditcard.csv
Results: reports/phase2_experiment.md
"""

import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

df = pd.read_csv(sys.argv[1])
y = df["Class"].values
df["hour_of_day"] = (df["Time"] // 3600) % 24
V = [f"V{i}" for i in range(1, 29)]
feature_sets = {
    "raw (Time,V,Amount)": ["Time"] + V + ["Amount"],
    "no Time": V + ["Amount"],
    "hour_of_day": V + ["Amount", "hour_of_day"],
}
idx = np.arange(len(df))
tr, tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=42)
va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=42)
spw_full = (y[tr] == 0).sum() / (y[tr] == 1).sum()


def run(name, cols, spw, old=False):
    X = df[cols].values
    params = dict(
        objective="binary:logistic",
        tree_method="hist",
        random_state=42,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
    )
    if old:
        params.update(n_estimators=100, learning_rate=0.1, eval_metric="auc", early_stopping_rounds=10)
    else:
        params.update(n_estimators=2000, learning_rate=0.05, eval_metric="aucpr", early_stopping_rounds=100)
    m = xgb.XGBClassifier(scale_pos_weight=spw, **params)
    t = time.time()
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    p = m.predict_proba(X[va])[:, 1]
    prec, rec, thr = precision_recall_curve(y[va], p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = np.nanargmax(f1[:-1])
    print(
        f"{name:<38} spw={spw:>6.1f} best_it={m.best_iteration:>4} "
        f"PR-AUC={average_precision_score(y[va], p):.4f} ROC={roc_auc_score(y[va], p):.4f} "
        f"bestF1={f1[i]:.4f}@{thr[i]:.3f} (P={prec[i]:.3f} R={rec[i]:.3f}) "
        f"prob[min,max]=[{p.min():.3f},{p.max():.3f}] {time.time() - t:.1f}s",
        flush=True,
    )


run("OLD setup (raw, auc, patience 10)", feature_sets["raw (Time,V,Amount)"], spw_full, old=True)
for fs, cols in feature_sets.items():
    for spw in (1.0, np.sqrt(spw_full), spw_full):
        run(fs, cols, spw)
