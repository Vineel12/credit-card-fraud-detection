# Model comparison (plan item 2.7)

`scripts/compare_models.py`. Data: train + validation part of the standard split (227,845 rows, 393 frauds); **the test split was not used**. Stratified 5-fold CV, seed 42. Features: V1-V28 + Amount. Class weighting: `scale_pos_weight=24.1` (boosted models) or `class_weight=balanced` (logistic regression, random forest). Boosted models early-stop on an inner 20% split of each training fold.

| Model | PR-AUC (mean ± std) | ROC-AUC | Recall @ P>=0.9 | Best F1 | Fit time / fold |
|---|---|---|---|---|---|
| xgboost | **0.8552** ± 0.0170 | 0.9827 | 0.8168 | 0.8679 | 6 s |
| lightgbm | **0.8497** ± 0.0192 | 0.9813 | 0.8142 | 0.8656 | 10 s |
| random_forest | **0.8443** ± 0.0155 | 0.9641 | 0.8142 | 0.8681 | 24 s |
| catboost | **0.8222** ± 0.0292 | 0.9756 | 0.6489 | 0.8473 | 8 s |
| logistic_regression | **0.7369** ± 0.0359 | 0.9837 | 0.2778 | 0.8215 | 1 s |

**Paired difference in PR-AUC vs. XGBoost** (same folds; positive = better than XGBoost):

| Model | Mean difference | Folds better / worse |
|---|---|---|
| catboost | -0.0330 (± 0.0236) | 0 / 5 |
| lightgbm | -0.0055 (± 0.0041) | 0 / 5 |
| logistic_regression | -0.1184 (± 0.0345) | 0 / 5 |
| random_forest | -0.0109 (± 0.0068) | 1 / 4 |

Per-fold PR-AUC:

| Fold | catboost | lightgbm | logistic_regression | random_forest | xgboost |
|---|---|---|---|---|---|
| 1 | 0.7838 | 0.8362 | 0.6906 | 0.8342 | 0.8451 |
| 2 | 0.8548 | 0.8484 | 0.7791 | 0.8460 | 0.8587 |
| 3 | 0.8325 | 0.8432 | 0.7621 | 0.8466 | 0.8460 |
| 4 | 0.8007 | 0.8376 | 0.7127 | 0.8270 | 0.8428 |
| 5 | 0.8394 | 0.8830 | 0.7398 | 0.8678 | 0.8835 |
## Conclusions (written after the run)

- **XGBoost stays.** It has the highest mean PR-AUC and beats every alternative in every fold, except random forest in 1 of 5. It is also the fastest to train of the strong models (about 6 s per fold).
- **LightGBM is a close second** (-0.006 on average, worse in all 5 folds). It needed care. With its default settings plus class weighting it collapsed (validation PR-AUC 0.13). Early stopping also has to watch PR-AUC alone: by default LightGBM stops when *any* tracked metric gets worse, and with class weighting the log loss does so immediately, which ended training after 1 tree. Both fixes are in the script.
- **Random forest** is competitive on PR-AUC (-0.011) but ranks less well overall (ROC-AUC 0.964) and is 4× slower to train.
- **CatBoost** trails (-0.033), mainly in recall at 90% precision (0.65 vs 0.82).
- **Logistic regression** has a high ROC-AUC (0.984) but weak precision-recall performance (PR-AUC 0.74, recall at 90% precision only 0.28). On data this imbalanced, ROC-AUC alone would have been misleading.
