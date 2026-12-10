# Model card — fraud detector v2.1

| | |
|---|---|
| **Model** | XGBoost gradient-boosted trees (`binary:logistic`), 512 trees, max depth 5, hyperparameters tuned with Optuna |
| **Version** | `v2.1` (the default). Files: `models/model_v2.1.json`, `models/metadata_v2.1.json` |
| **Trained** | 2026-12-01, `python -m src.train` (deterministic, seed 42, about 15 s on a laptop CPU) |
| **Output** | A **calibrated** probability that the transaction is fraud, plus a yes/no decision at the threshold saved with the model (**0.193**, i.e. flag at a 19% or higher chance of fraud) |
| **Explanations** | SHAP TreeExplainer: per-transaction feature contributions via `/api/v1/explain` |
| **Reports** | [training report](../reports/training_report_v2.1.md), [model comparison](../reports/model_comparison.md), [tuning](../reports/tuning/xgb_tuning.md), [calibration](../reports/calibration_comparison.md) |

## Intended use

- Scoring card transactions in the format of the training data (the anonymised `V1`–`V28` features plus `Amount`), as a **decision-support** signal: flag transactions for review or step-up verification.
- A portfolio and learning project showing an end-to-end ML service: training, serving, explainability, monitoring and deployment.

**Not intended for** automatically blocking transactions or accounts without human review, or for use on data from another bank or card network. The PCA features are specific to this dataset and cannot be computed for new transactions elsewhere (see Limitations).

## Data

[Kaggle "Credit Card Fraud Detection"](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group): European cardholders, September 2013, **2 days**.

- 284,807 transactions, of which **492 are fraud (0.173%)**: a 1:578 class imbalance.
- `V1`–`V28` are PCA components of the original (confidential) features. `Amount` is the transaction amount. `Time` is the seconds since the first transaction in the dataset.
- Notable pattern: 24% of frauds are between $0.90 and $1.10 and 5.5% are $0, compared with 5.8% and 0.6% of legitimate transactions. This is typical of card testing. See the [EDA charts](eda/README.md).

**Features used:** `V1`–`V28` and `Amount` (29 features). `Time` is excluded on purpose: it cannot be computed for a live transaction. Including it, or an hour-of-day feature derived from it, changed validation PR-AUC by less than 0.01, which is noise at this sample size ([experiment](../reports/phase2_experiment.md)).

## How the model was chosen

Each choice was made **without the test split**: on cross-validation folds or on the validation split. Test was used once, for the numbers below.

| Step | Result |
|---|---|
| **Model family** (5-fold CV) | XGBoost had the highest PR-AUC (0.855) and won every fold against LightGBM (0.850), random forest (0.844), CatBoost (0.822) and logistic regression (0.737) |
| **Hyperparameters** (40 Optuna trials on validation, then checked on 5 CV folds) | Tuned settings (depth 5, learning rate 0.063, L2 regularisation 2.06, `scale_pos_weight` 84) beat the v2.0 settings in 4 of 5 folds, but only by +0.001 PR-AUC. **That gain is within noise**: v2.0's settings were already near-optimal |
| **Calibration** (validation halved 10 times) | Platt scaling lowered held-out log loss from 0.00353 to 0.00294. Isotonic regression was *worse* than no calibration (0.00429), because it overfits with about 50 frauds per half |
| **Threshold** | Maximises F1 on validation, applied to calibrated probabilities. A cost-based alternative is available: `--threshold-strategy cost` |

**Training procedure:** stratified 60/20/20 train/validation/test split. Early stopping on validation PR-AUC (patience 100). Platt calibration and the threshold are both fitted on validation.

## Performance

On the held-out **test split** (56,962 transactions, 99 frauds) at threshold 0.193:

| Metric | **v2.1** | 95% CI | v2.0 (for comparison) |
|---|---|---|---|
| **PR-AUC** | **0.879** | — | 0.881 |
| ROC-AUC | 0.977 | — | 0.975 |
| **Precision**: share of flagged transactions that are fraud | **0.902** (83 / 92) | 0.82 – 0.95 | 0.952 (80 / 84) |
| **Recall**: share of frauds caught | **0.838** (83 / 99) | 0.75 – 0.90 | 0.808 (80 / 99) |
| F1 | 0.869 | — | 0.874 |
| Confusion matrix | 83 caught, **9 false alarms**, **16 missed** | — | 80 / 4 / 19 |
| Cost (missed fraud = 100, false alarm = 5) | **1,645** | — | 1,920 |

**v2.1 and v2.0 rank transactions equally well**: the PR-AUC difference is noise. Their thresholds sit at different trade-offs. v2.1 catches 3 more frauds and raises 5 more false alarms, and costs less under the example costs. If false alarms matter more to you, raise the threshold (`FRAUD_THRESHOLD`) or retrain with `--threshold-strategy cost`. v2.0 is still available with `MODEL_VERSION=v2.0`.

**Calibration** (test split): the probabilities now mean what they say.

| Score band | Transactions | Mean predicted probability | Observed fraud rate |
|---|---|---|---|
| 0–1% | 56,699 | 0.03% | 0.02% |
| 1–10% | 164 | 2.4% | 3.7% |
| 10–50% | 14 | 24% | 14% |
| 50–100% | 85 | **95.5%** | **95.3%** |

Log loss improved from 0.00270 (raw scores) to 0.00226. The 10–50% band holds only 14 transactions, so its gap is noisy.

Accuracy is not reported on purpose: a model that never flags fraud would be 99.83% accurate.

**What drives the predictions:** `V14` and `V4` dominate, followed by `V12` and `V10` ([SHAP chart](eda/shap_importance.png)).

**Serving speed** (Docker container, one worker, sequential requests):

| Request | Server time | End to end |
|---|---|---|
| Single prediction | p50 4.6 ms | about 7 ms from the Windows host (v2.0), about 12 ms container-to-container through Docker Desktop |
| Explanation | p50 8.9 ms | about 12–16 ms |
| Batch of 1000 | — | 45–75 ms: roughly 13,000–22,000 transactions/s |

Reproduce with `python scripts/benchmark_api.py`.

## Limitations

- **The features don't exist outside this dataset.** `V1`–`V28` come from a PCA fitted on confidential data. A real deployment needs the original features and a model retrained on them.
- **Expect lower scores on future traffic.** The headline numbers use a random split. A **time-based split** (train on hours 0–33, test on hours 40–48; [report](../reports/time_split_evaluation.md)) gives **PR-AUC 0.80 and recall 73%** (55 of 75), against 0.88 and 84% on the random split; precision holds at about 0.90. The fraud rate also shifts over the 2 days (0.21% → 0.10% → 0.13%). With only 48 hours, a proper rolling evaluation over several periods isn't possible. Train with `--split time` to use the time split.
- **Duplicate transactions.** The dataset has 1,081 exact duplicate rows. 3.8% of test rows (including 5 of the 99 test frauds) have an identical twin in the training split. Without them, test PR-AUC is 0.872 instead of 0.879. Removing duplicates before splitting would make the estimate cleaner. `src.retrain` already drops feedback that duplicates evaluation rows.
- **Training is deterministic per platform only.** The Windows and Linux XGBoost builds give slightly different models (same recall, slightly different threshold and false-alarm count).
- **Small number of frauds.** The 99 test frauds make recall uncertain (75–90%) and mean that differences of a few points between models are noise.
- **Explanations describe the raw model score.** SHAP values add up to the uncalibrated log-odds; the served probability is that score after Platt scaling. Also, the explainer's baseline (`expected_value`) is weighted by the trees' internal statistics, which the heavy fraud weighting skews, so it is not the average prediction. The per-feature contributions are exact, but compare them with each other rather than reading the baseline as "a typical transaction". A background-data explainer would fix the baseline.
- **No cost data.** The threshold maximises F1. If the cost of a missed fraud versus a false alarm is known, retrain with `--threshold-strategy cost --cost-fn X --cost-fp Y`.

## Monitoring

The API exports per-feature and score **PSI drift** against the training distributions (`fraud_feature_psi`, `fraud_score_psi`), the fraud flag rate, and latency. Alerts fire on PSI above 0.2 for 30 minutes, and when the flag rate exceeds 2%, which is 10× the training base rate. See [DEPLOYMENT.md](DEPLOYMENT.md#monitoring). Every prediction is written to the audit log with the model version and threshold.

## Ethical considerations

- A false alarm inconveniences a legitimate customer. A missed fraud costs money. The current threshold produces about 9 false alarms per 57,000 transactions on the test split.
- Explanations (`/explain`) are available for every decision so a reviewer can see why a transaction was flagged. Because the features are anonymised PCA components, those explanations are useful to analysts but not to customers.
- The dataset contains no demographic attributes, so fairness across customer groups cannot be measured with this data.
