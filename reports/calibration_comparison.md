# Calibration comparison (plan item 2.9)

`scripts/compare_calibration.py`. Model trained on the train split (tuned params). The validation split (56,961 rows, 98 frauds) was halved 10 times (stratified): each calibrator was fitted on one half and scored on the other. **The test split was not used.**

| Method | Log loss (mean ± std) | Brier score | abs(mean predicted - observed rate) |
|---|---|---|---|
| none | 0.00353 ± 0.00047 | 0.000510 | 0.00019 |
| platt | 0.00294 ± 0.00032 | 0.000497 | 0.00012 |
| isotonic | 0.00429 ± 0.00128 | 0.000519 | 0.00012 |

**Chosen: `platt`** (lower held-out log loss of the two calibrators).
