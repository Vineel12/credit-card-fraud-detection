# Effect of repeated transactions

`scripts/compare_deduplication.py`. The model never sees `Time`, so rows with the same V1-V28, Amount and label are the same example to it, even at different times.

- 284,807 rows, of which 9,144 repeat an earlier row (19 of them fraud). Only 1,081 of those also have the same `Time`.
- 275,663 rows and 473 frauds remain.

Test results over 10 random splits (mean ± standard deviation), v2.1 settings:

| Metric | Old procedure (its own test rows) | Repeats removed | Repeats in training, same clean test rows |
|---|---|---|---|
| PR-AUC | 0.859 ± 0.041 | **0.852 ± 0.030** | 0.850 ± 0.029 |
| ROC-AUC | 0.981 ± 0.008 | **0.979 ± 0.011** | 0.981 ± 0.008 |
| Precision | 0.932 ± 0.048 | **0.934 ± 0.021** | 0.917 ± 0.034 |
| Recall | 0.803 ± 0.044 | **0.799 ± 0.047** | 0.803 ± 0.042 |

Effect on the model itself (last two columns, same test rows): PR-AUC +0.0022 ± 0.0013 (standard error) from removing the repeats; higher in 7 of 10 splits. The splits share data, so the standard error is too small if anything.
