# Velocity and aggregate features on IEEE-CIS

`scripts/ieee_entity_features.py`. This experiment is separate from the served model. All variants use the same time split and the same XGBoost settings, fixed in advance; only the features differ. Early stopping and the F1 threshold use validation.

The data has no customer or merchant ID. `card` is an approximation: card1 + addr1 + the day the card was first used. Every history feature uses strictly earlier transactions only.

| Split | Days covered | Transactions | Frauds | Fraud rate |
|---|---|---|---|---|
| train | 1–101 | 354,324 | 11,988 | 3.38% |
| val | 101–141 | 118,108 | 4,611 | 3.90% |
| test | 141–183 | 118,108 | 4,064 | 3.44% |

63% of test transactions have at least one earlier transaction on the same `card`.

## Results

| Features | Columns | Trees | Val PR-AUC | Test PR-AUC | Gain (95% CI) | Test ROC-AUC | Precision | Recall | Recall @ precision >= 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| Original columns | 431 | 808 | 0.6294 | 0.5096 | – | 0.8875 | 0.557 | 0.457 | 0.218 |
| + card history | 442 | 627 | 0.6249 | 0.5071 | -0.0024 (-0.0080 to +0.0036) | 0.8930 | 0.562 | 0.443 | 0.196 |
| + card, card1 and email history | 464 | 769 | 0.6216 | 0.5092 | -0.0004 (-0.0093 to +0.0084) | 0.8930 | 0.577 | 0.446 | 0.216 |
| Raw payment columns | 63 | 1227 | 0.3897 | 0.3050 | – | 0.8270 | 0.320 | 0.331 | 0.037 |
| Raw + card, card1 and email history | 96 | 685 | 0.3870 | 0.3178 | +0.0128 (-0.0144 to +0.0392) | 0.8498 | 0.342 | 0.353 | 0.033 |

`Raw payment columns` leaves out the C, D and V columns: counts, time gaps and other features the data provider had already built. Gains are measured against the variant without history in the same group. The raw group was added after the first three results were known, to find out why history did not help there, so treat it as exploratory.

Best on validation: **Original columns**. The intervals resample whole cards, because payments on one card are not independent. They do not cover the variation from retraining.

## Most useful features (raw columns + history, share of total gain)

| Feature | Share |
|---|---|
| `R_emaildomain` | 4.5% |
| `card2` | 4.1% |
| `TransactionAmt` | 3.8% |
| `card1` | 3.2% |
| `card_count_7d` | 3.1% |
| `card_amount_sum_7d` | 3.0% |
| `email_count_prior` | 2.9% |
| `addr1` | 2.7% |
| `card1_amount_mean_prior` | 2.7% |
| `card1_count_prior` | 2.5% |
| `email_amount_to_mean` | 2.4% |
| `card1_amount_std_prior` | 2.4% |
| `P_emaildomain` | 2.2% |
| `DeviceInfo` | 2.2% |
| `id_02` | 2.0% |
