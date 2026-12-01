# Training report - v2.0

- Data: `creditcard.csv`. Split: train 170,884 / validation 56,961 / test 56,962 (stratified)
- Training time: 16.0 s, best_iteration: 705
- scale_pos_weight: sqrt (24.0)
- Threshold: **0.7741**, chosen on validation by `f1` (costs: missed fraud 100, false alarm 5)
- Test probability range: min 0.0000, median 0.0000, max 1.0000

| Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ P>=0.9 | TP / FP / FN / TN | Cost |
|---|---|---|---|---|---|---|---|---|
| Validation | 0.8302 | 0.9833 | 0.9268 | 0.7755 | 0.8444 | 0.7755 | 76 / 6 / 22 / 56857 | 2,230 |
| **Test** | 0.8808 | 0.9750 | 0.9524 | 0.8081 | 0.8743 | 0.8384 | 80 / 4 / 19 / 56859 | 1,920 |

The test split is used only for this report. The threshold and early stopping both use validation.
