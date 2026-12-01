# Training report - v2.1

- Data: `creditcard.csv`. Split: train 170,884 / validation 56,961 / test 56,962 (stratified)
- Training time: 13.1 s, best_iteration: 511
- scale_pos_weight: tuned (84.2)
- Threshold: **0.1933**, chosen on validation by `f1` (costs: missed fraud 100, false alarm 5)
- Test probability range: min 0.0000, median 0.0001, max 0.9988

| Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ P>=0.9 | TP / FP / FN / TN | Cost |
|---|---|---|---|---|---|---|---|---|
| Validation | 0.8353 | 0.9801 | 0.8977 | 0.8061 | 0.8495 | 0.7959 | 79 / 9 / 19 / 56854 | 1,945 |
| **Test** | 0.8789 | 0.9769 | 0.9022 | 0.8384 | 0.8691 | 0.8384 | 83 / 9 / 16 / 56854 | 1,645 |

The test split is used only for this report. The threshold and early stopping both use validation.

## Calibration (platt, fitted on validation)

| Test split | Brier score | Log loss | Mean predicted | Observed fraud rate |
|---|---|---|---|---|
| Raw scores | 0.000379 | 0.00270 | 0.00165 | 0.00174 |
| Calibrated | 0.000350 | 0.00226 | 0.00181 | 0.00174 |

Calibrated probabilities by score band (test split):

| Band | Transactions | Mean predicted | Observed fraud rate |
|---|---|---|---|
| 0%-1% | 56,699 | 0.0003 | 0.0002 |
| 1%-10% | 164 | 0.0235 | 0.0366 |
| 10%-50% | 14 | 0.2417 | 0.1429 |
| 50%-100% | 85 | 0.9547 | 0.9529 |
