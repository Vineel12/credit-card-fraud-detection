# XGBoost tuning (plan item 2.8)

`scripts/tune_xgboost.py`, 40 Optuna TPE trials (seed 42). Objective: PR-AUC on the validation split, with early stopping (patience 100) on the same split. **The test split was not used.**

## Search result (validation split)

| | Validation PR-AUC |
|---|---|
| Current parameters | 0.8325 |
| Best trial (#26) | 0.8353 |

Best parameters (saved to `reports/tuning/xgb_best_params.json`):

| Parameter | Current | Tuned |
|---|---|---|
| `max_depth` | 6 | 5 |
| `learning_rate` | 0.05 | 0.0629 |
| `min_child_weight` | - | 0.6696 |
| `subsample` | 0.8 | 0.7012 |
| `colsample_bytree` | 0.8 | 0.8658 |
| `gamma` | - | 0.06701 |
| `reg_lambda` | - | 2.064 |
| `reg_alpha` | - | 0.01232 |
| `scale_pos_weight` | 24.047199350655568 | 84.18 |

## Check: 5-fold cross-validation on train + validation

Many trials on one validation split can overfit it, so both parameter sets were re-scored on CV folds the search never saw (inner 20% split for early stopping).

| Fold | Current | Tuned | Difference |
|---|---|---|---|
| 1 | 0.8430 | 0.8477 | +0.0047 |
| 2 | 0.8533 | 0.8607 | +0.0073 |
| 3 | 0.8447 | 0.8470 | +0.0023 |
| 4 | 0.8473 | 0.8340 | -0.0133 |
| 5 | 0.8846 | 0.8897 | +0.0051 |
| **Mean** | **0.8546** | **0.8558** | **+0.0012** |

Tuned parameters win in 4 of 5 folds. **Recommendation: adopt the tuned parameters.**
