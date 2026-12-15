# Training report - v2.3

- Data: `creditcard.csv`. Split: train 165,397 / validation 55,133 / test 55,133 (random split)
- Repeated transactions: removed before splitting
- Training time: 7.9 s, best_iteration: 317
- scale_pos_weight: tuned (84.2)
- Threshold: **0.3212**, chosen on validation by `f1` (costs: missed fraud 100, false alarm 5)
- Test probability range: min 0.0000, median 0.0001, max 0.9988

| Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ P>=0.9 | TP / FP / FN / TN | Cost |
|---|---|---|---|---|---|---|---|---|
| Validation | 0.8547 | 0.9791 | 0.9277 | 0.8105 | 0.8652 | 0.8105 | 77 / 6 / 18 / 55032 | 1,830 |
| **Test** | 0.8237 | 0.9829 | 0.9012 | 0.7766 | 0.8343 | 0.7766 | 73 / 8 / 21 / 55031 | 2,140 |

The test split is used only for this report. The threshold and early stopping both use validation.

## Calibration (platt, fitted on validation)

| Test split | Brier score | Log loss | Mean predicted | Observed fraud rate |
|---|---|---|---|---|
| Raw scores | 0.000514 | 0.00329 | 0.00166 | 0.00170 |
| Calibrated | 0.000481 | 0.00288 | 0.00168 | 0.00170 |

Calibrated probabilities by score band (test split):

| Band | Transactions | Mean predicted | Observed fraud rate |
|---|---|---|---|
| 0%-1% | 54,894 | 0.0002 | 0.0003 |
| 1%-10% | 145 | 0.0204 | 0.0276 |
| 10%-50% | 16 | 0.2417 | 0.3125 |
| 50%-100% | 78 | 0.9360 | 0.9103 |
