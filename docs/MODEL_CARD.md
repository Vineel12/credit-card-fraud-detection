# Model card — fraud detector v2.3

| | |
|---|---|
| **Model** | XGBoost gradient-boosted trees (`binary:logistic`), 318 trees, max depth 5, hyperparameters tuned with Optuna |
| **Version** | `v2.3` (the default). Files: `models/model_v2.3.json`, `models/metadata_v2.3.json`. Same settings as v2.1, but trained and tested without repeated transactions. v2.2 was a rejected retraining candidate |
| **Trained** | 2026-12-15, `python -m src.train` (deterministic, seed 42, about 10 s on a laptop CPU) |
| **Output** | A **calibrated** probability that the transaction is fraud, plus a yes/no decision at the threshold saved with the model (**0.321**, i.e. flag at a 32% or higher chance of fraud) |
| **Explanations** | SHAP TreeExplainer: per-transaction feature contributions via `/api/v1/explain` |
| **Reports** | [training report](../reports/training_report_v2.3.md), [repeated transactions](../reports/deduplication.md), [model comparison](../reports/model_comparison.md), [tuning](../reports/tuning/xgb_tuning.md), [calibration](../reports/calibration_comparison.md) |

## Intended use

- Scoring card transactions in the format of the training data (the anonymised `V1`–`V28` features plus `Amount`), as a **decision-support** signal: flag transactions for review or step-up verification.
- A portfolio and learning project showing an end-to-end ML service: training, serving, explainability, monitoring and deployment.

**Not intended for** automatically blocking transactions or accounts without human review, or for use on data from another bank or card network. The PCA features are specific to this dataset and cannot be computed for new transactions elsewhere (see Limitations).

## Data

[Kaggle "Credit Card Fraud Detection"](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group): European cardholders, September 2013, **2 days**.

- 284,807 transactions, of which **492 are fraud (0.173%)**: a 1:578 class imbalance.
- **9,144 of those rows repeat an earlier one** in everything the model sees (V1–V28, Amount and label); 19 are frauds. They are removed before splitting, which leaves **275,663 transactions and 473 frauds**.
- `V1`–`V28` are PCA components of the original (confidential) features. `Amount` is the transaction amount. `Time` is the seconds since the first transaction in the dataset.
- Notable pattern: 24% of frauds are between $0.90 and $1.10 and 5.5% are $0, compared with 5.8% and 0.6% of legitimate transactions. This is typical of card testing. See the [EDA charts](eda/README.md).

**Features used:** `V1`–`V28` and `Amount` (29 features). `Time` is excluded on purpose: it cannot be computed for a live transaction. Including it, or an hour-of-day feature derived from it, changed validation PR-AUC by less than 0.01, which is noise at this sample size ([experiment](../reports/phase2_experiment.md)).

## How the model was chosen

Each choice was made **without the test split of that time**: on cross-validation folds or on the validation split. These choices date from v2.1, before repeated transactions were removed. Removing them changed the split, so some of v2.3's test rows were used for choosing these settings. The effect should be small, since tuning itself gained only about 0.001 PR-AUC.

| Step | Result |
|---|---|
| **Model family** (5-fold CV) | XGBoost had the highest PR-AUC (0.855) and won every fold against LightGBM (0.850), random forest (0.844), CatBoost (0.822) and logistic regression (0.737) |
| **Hyperparameters** (40 Optuna trials on validation, then checked on 5 CV folds) | Tuned settings (depth 5, learning rate 0.063, L2 regularisation 2.06, `scale_pos_weight` 84) beat the v2.0 settings in 4 of 5 folds, but only by +0.001 PR-AUC. **That gain is within noise**: v2.0's settings were already near-optimal |
| **Calibration** (validation halved 10 times) | Platt scaling lowered held-out log loss from 0.00353 to 0.00294. Isotonic regression was *worse* than no calibration (0.00429), because it overfits with about 50 frauds per half |
| **Threshold** | Maximises F1 on validation, applied to calibrated probabilities. A cost-based alternative is available: `--threshold-strategy cost` |

**Training procedure:** remove repeated transactions, then a stratified 60/20/20 train/validation/test split. Early stopping on validation PR-AUC (patience 100). Platt calibration and the threshold are both fitted on validation.

## Performance

**Expect a PR-AUC of about 0.85.** Over 10 random splits it averaged **0.852 ± 0.030** (standard deviation), with precision 0.93 and recall 0.80 ([report](../reports/deduplication.md)). Any single split is a noisy estimate, because it has only about 95 test frauds.

The shipped model's own **test split** (55,133 transactions, 94 frauds) is a below-average draw. At threshold 0.321:

| Metric | **v2.3** | 95% CI |
|---|---|---|
| **PR-AUC** | **0.824** | — |
| ROC-AUC | 0.983 | — |
| **Precision**: share of flagged transactions that are fraud | **0.901** (73 / 81) | 0.82 – 0.95 |
| **Recall**: share of frauds caught | **0.777** (73 / 94) | 0.68 – 0.85 |
| F1 | 0.834 | — |
| Confusion matrix | 73 caught, **8 false alarms**, **21 missed** | — |
| Cost (missed fraud = 100, false alarm = 5) | **2,140** | — |

**v2.3 is not a worse model than v2.1.** v2.1 scored 0.879, but on different test rows: an above-average draw that also contained repeats of training rows. Trained with and without the repeats and tested on the same clean rows, the two approaches differ by only 0.002 PR-AUC, slightly in favour of removing them. v2.1 is still available: `python -m src.models.registry activate v2.1 --reason "..."`. To rebuild it, use `python -m src.train --version v2.1 --keep-duplicates`.

If false alarms matter more or less to you, change the threshold (`FRAUD_THRESHOLD`) or retrain with `--threshold-strategy cost`.

**Calibration** (test split): the probabilities are close to what they claim.

| Score band | Transactions | Mean predicted probability | Observed fraud rate |
|---|---|---|---|
| 0–1% | 54,894 | 0.02% | 0.03% |
| 1–10% | 145 | 2.0% | 2.8% |
| 10–50% | 16 | 24% | 31% |
| 50–100% | 78 | **93.6%** | **91.0%** |

Log loss improved from 0.00329 (raw scores) to 0.00288. The 10–50% band holds only 16 transactions, so its gap is noisy.

Accuracy is not reported on purpose: a model that never flags fraud would be 99.83% accurate.

**What drives the predictions:** `V14` and `V4` dominate, followed by `V12` and `V10` ([SHAP chart](eda/shap_importance.png), made with v2.1).

**Serving speed** (Docker container, one worker, sequential requests):

| Request | Server time | End to end |
|---|---|---|
| Single prediction | p50 4.6 ms | about 7 ms from the Windows host (v2.0), about 12 ms container-to-container through Docker Desktop |
| Explanation | p50 8.9 ms | about 12–16 ms |
| Batch of 1000 | — | 45–75 ms: roughly 13,000–22,000 transactions/s |

Reproduce with `python scripts/benchmark_api.py`.

## Limitations

- **The features don't exist outside this dataset.** `V1`–`V28` come from a PCA fitted on confidential data. A real deployment needs the original features and a model retrained on them.
- **Expect lower scores on future traffic.** The headline numbers use a random split. A **time-based split** (train on the earliest 60%, test on the latest 20%), also without repeats, gives **PR-AUC 0.78, precision 0.87 and recall 74%** (55 of 74), against about 0.85, 0.93 and 80% on average over random splits. The [detailed comparison](../reports/time_split_evaluation.md) was made with v2.1's data handling. The fraud rate also shifts over the 2 days. With only 48 hours, a proper rolling evaluation over several periods isn't possible. Train with `--split time` to use the time split.
- **Repeated transactions are removed, but the cause is unknown.** Only 1,081 of the 9,144 repeats have the same `Time`; the rest could be genuine recurring payments. Removing them avoids identical rows in training and test, but makes the data slightly different from real traffic.
- **Training is deterministic per platform only.** The Windows and Linux XGBoost builds give slightly different models (same recall, slightly different threshold and false-alarm count).
- **Small number of frauds.** The 94 test frauds make recall uncertain (68–85%) and mean that differences of a few points between models are noise.
- **Explanations describe the raw model score.** SHAP values add up to the uncalibrated log-odds; the served probability is that score after Platt scaling. Also, the explainer's baseline (`expected_value`) is weighted by the trees' internal statistics, which the heavy fraud weighting skews, so it is not the average prediction. The per-feature contributions are exact, but compare them with each other rather than reading the baseline as "a typical transaction". A background-data explainer would fix the baseline.
- **No cost data.** The threshold maximises F1. If the cost of a missed fraud versus a false alarm is known, retrain with `--threshold-strategy cost --cost-fn X --cost-fp Y`.

## Monitoring

The API exports per-feature and score **PSI drift** against the training distributions (`fraud_feature_psi`, `fraud_score_psi`), the fraud flag rate, and latency. Alerts fire on PSI above 0.2 for 30 minutes, and when the flag rate exceeds 2%, which is 10× the training base rate. See [DEPLOYMENT.md](DEPLOYMENT.md#monitoring). Every prediction is written to the audit log with the model version and threshold.

## Ethical considerations

- A false alarm inconveniences a legitimate customer. A missed fraud costs money. The current threshold produces about 8 false alarms per 55,000 transactions on the test split.
- Explanations (`/explain`) are available for every decision so a reviewer can see why a transaction was flagged. Because the features are anonymised PCA components, those explanations are useful to analysts but not to customers.
- The dataset contains no demographic attributes, so fairness across customer groups cannot be measured with this data.
