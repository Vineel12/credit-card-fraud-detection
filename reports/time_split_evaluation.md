# Random split vs. time-based split

`scripts/time_split_evaluation.py`. Both runs use the v2.1 setup: tuned XGBoost settings, Platt calibration and the F1 threshold, all fitted on validation. Only the split differs. Each test split was evaluated once.

**Random (stratified) split**

| Split | Hours covered | Transactions | Frauds | Fraud rate |
|---|---|---|---|---|
| Train | 0.0–48.0 h | 170,884 | 295 | 0.173% |
| Validation | 0.0–48.0 h | 56,961 | 98 | 0.172% |
| Test | 0.0–48.0 h | 56,962 | 99 | 0.174% |

**Time split: earliest 60% / next 20% / latest 20%**

| Split | Hours covered | Transactions | Frauds | Fraud rate |
|---|---|---|---|---|
| Train | 0.0–33.4 h | 170,884 | 360 | 0.211% |
| Validation | 33.4–40.3 h | 56,961 | 57 | 0.100% |
| Test | 40.3–48.0 h | 56,962 | 75 | 0.132% |

## Test results

| Metric | Random split | **Time split** |
|---|---|---|
| PR-AUC | 0.8786 | **0.8000** |
| ROC-AUC | 0.9791 | **0.9831** |
| Recall @ precision >= 0.9 | 0.8384 | **0.7600** |
| Precision (95% CI) | 0.933 (0.86–0.97) | **0.902** (0.80–0.95) |
| Recall (95% CI) | 0.838 (0.75–0.90) | **0.733** (0.62–0.82) |
| F1 | 0.8830 | **0.8088** |
| Caught / false alarms / missed | 83 / 6 / 16 | **55 / 6 / 20** |
| Threshold (chosen on validation) | 0.2966 | 0.4963 |

## Conclusions (written after the run)

- **The random-split scores are optimistic.** Training on earlier hours and testing on later ones drops PR-AUC from 0.879 to **0.800** and recall from 84% to **73%** (55 of 75 frauds caught). Precision holds up (0.93 → 0.90). The time split is the better estimate of how the model would do on future traffic.
- **The fraud rate itself moves over time**: 0.21% in the training hours, 0.10% in validation and 0.13% in test. A random split hides this shift, because every split gets the same 0.17%.
- **ROC-AUC barely reacts** (0.979 → 0.983, slightly *up*) while PR-AUC falls 8 points. On data this imbalanced, ROC-AUC is dominated by the 99.8% legitimate transactions; it is not a good guide to how many frauds are caught.
- **Uncertainty is large**: 75 test frauds give a recall interval of 62–82%. With only 48 hours of data, the time split can't be repeated over several periods (e.g. rolling weekly windows), which a real evaluation would do.
- **Cross-platform note:** this run was on Windows. Its random split matches the committed v2.1 report (trained in the Linux dev container) on recall (83 of 99), but differs slightly in threshold (0.30 vs 0.19) and false alarms (6 vs 9). XGBoost builds differ slightly between platforms, so training is deterministic per platform, not across platforms.
