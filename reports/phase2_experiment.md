# Phase 2 experiment — training setup (2026-12-01)

Script: `scripts/experiment_training_setup.py`. The data is split stratified 60/20/20 (seed 42). Every number below comes from the **validation** split (56,961 rows, 98 frauds). The test split was not used.

"New" setup: `eval_metric="aucpr"`, `learning_rate=0.05`, up to 2000 trees, early-stopping patience 100.
"Old" setup: `eval_metric="auc"`, `learning_rate=0.1`, 100 trees, patience 10 (as in v1.0).

| Features | scale_pos_weight | best_iteration | PR-AUC | ROC-AUC | Best F1 (threshold) |
|---|---|---|---|---|---|
| **Old setup**: Time, V1–V28, Amount | 578 (full ratio) | 33 | **0.688** | 0.986 | 0.783 (0.840) |
| Time, V1–V28, Amount | 1 | 249 | 0.828 | 0.980 | 0.853 (0.276) |
| Time, V1–V28, Amount | 24 (sqrt) | 411 | 0.834 | 0.987 | 0.844 (0.595) |
| Time, V1–V28, Amount | 578 | 746 | 0.836 | 0.982 | 0.846 (0.498) |
| V1–V28, Amount (no Time) | 1 | 293 | 0.824 | 0.980 | 0.843 (0.239) |
| **V1–V28, Amount (no Time)** | **24 (sqrt)** | **705** | **0.830** | **0.983** | **0.844 (0.774)** |
| V1–V28, Amount (no Time) | 578 | 764 | 0.833 | 0.983 | 0.844 (0.881) |
| V1–V28, Amount, hour_of_day | 1 | 401 | 0.827 | 0.981 | 0.851 (0.089) |
| V1–V28, Amount, hour_of_day | 24 | 458 | 0.830 | 0.986 | 0.849 (0.805) |
| V1–V28, Amount, hour_of_day | 578 | 534 | 0.831 | 0.985 | 0.844 (0.848) |

## Conclusions

1. **The old setup was the problem (plan item 2.3).** Early stopping on ROC-AUC with patience 10 stopped far too soon. The new setup lifts PR-AUC from 0.69 to about 0.83 with the same data and the same features.
2. **Feature-set differences are noise.** They are ≤0.01 PR-AUC, and with only 98 validation frauds, one fraud more or less moves these metrics by about 0.01. `Time` is dropped because it can't be computed for a live transaction. `hour_of_day` is not added, because it brings no gain and relies on assuming the dataset starts at midnight.
3. **scale_pos_weight = sqrt(ratio) ≈ 24** gives the same PR-AUC as the full ratio, slightly better ROC-AUC, and fewer trees. It is the new default.
4. The old setup's best threshold was 0.84, right at its probability ceiling. With the new setup, probabilities cover the full 0–1 range.
