# Model card — fraud detector v2.0

| | |
|---|---|
| **Model** | XGBoost gradient-boosted trees (`binary:logistic`), 705 trees, max depth 6 |
| **Version** | `v2.0`. Files: `models/model_v2.0.json`, `models/metadata_v2.0.json` |
| **Trained** | 2026-12-01, `python -m src.train --version v2.0` (deterministic, seed 42, about 15 s on a laptop CPU) |
| **Output** | Probability that a transaction is fraud, plus a yes/no decision at the threshold saved with the model (**0.7741**) |
| **Explanations** | SHAP TreeExplainer: per-transaction feature contributions via `/api/v1/explain` |
| **Full training report** | [reports/training_report_v2.0.md](../reports/training_report_v2.0.md) |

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

## Training procedure

| Step | Choice | Why |
|---|---|---|
| Split | Stratified random split: 60% train / 20% validation / 20% test | The test split is used once, for the final report |
| Class imbalance | `scale_pos_weight = sqrt(578) ≈ 24` | Same PR-AUC as the full ratio, slightly better ROC-AUC, fewer trees |
| Early stopping | On validation **PR-AUC**, learning rate 0.05, patience 100 | The old setup (ROC-AUC, patience 10) stopped after about 10–30 trees, which cost about 0.14 PR-AUC |
| Threshold | Maximises F1 on **validation** | Saved with the model. A cost-based alternative is available: `--threshold-strategy cost` |

## Performance

On the held-out **test split** (56,962 transactions, 99 frauds) at threshold 0.7741:

| Metric | Value | 95% confidence interval |
|---|---|---|
| **PR-AUC** (average precision) | **0.881** | — |
| ROC-AUC | 0.975 | — |
| **Precision**: share of flagged transactions that are fraud | **0.952** (80 / 84) | 0.88 – 0.98 |
| **Recall**: share of frauds caught | **0.808** (80 / 99) | 0.72 – 0.87 |
| F1 | 0.874 | — |
| Recall when precision must be at least 0.9 | 0.838 | — |
| Confusion matrix | 80 caught, **4 false alarms**, **19 missed**, 56,859 correctly passed | — |

Validation scores were slightly lower (PR-AUC 0.830, precision 0.927, recall 0.776). With fewer than 100 frauds per split, differences of a few points between splits are within noise, as the wide confidence intervals show.

Accuracy is not reported on purpose: a model that never flags fraud would be 99.83% accurate.

**For comparison, v1.0** reported precision 0.235 and recall 0.857 at threshold 0.5. Its tuned threshold of 0.80 was chosen on the test set itself, so those numbers were optimistic. On identical validation data, the v1.0 training setup reaches PR-AUC 0.688 against 0.830 for v2.0.

**What drives the predictions:** `V14` and `V4` dominate, followed by `V10` and `V12` ([SHAP chart](eda/shap_importance.png)).

**Serving speed** (Docker container on a laptop, one worker, sequential requests):

| Request | Latency |
|---|---|
| Single prediction | p50 7 ms, p95 8 ms end to end (4 ms inside the server) |
| Explanation | p50 12 ms |
| Batch of 1000 | about 45 ms, roughly 22,000 transactions/s |

## Limitations

- **The features don't exist outside this dataset.** `V1`–`V28` come from a PCA fitted on confidential data. A real deployment needs the original features and a model retrained on them. The API serves this dataset's format.
- **Only 2 days of data, and a random split.** Fraud patterns change over weeks and months. A time-based split (train on earlier, test on later transactions) would give a more realistic estimate. With only 48 hours, it was not attempted.
- **Small number of frauds.** The 99 test frauds make the recall estimate uncertain (72–87%).
- **Probabilities are not calibrated.** `scale_pos_weight` pushes scores upwards, so `fraud_probability = 0.8` does not mean an 80% chance of fraud. Use the yes/no decision, or calibrate first (plan item 2.9).
- **No cost data.** The threshold maximises F1. If the cost of a missed fraud versus a false alarm is known, retrain with `--threshold-strategy cost --cost-fn X --cost-fp Y`.
- **No baseline comparison yet** with logistic regression, random forest or LightGBM (plan item 2.7).

## Monitoring

The API exports per-feature and score **PSI drift** against the training distributions (`fraud_feature_psi`, `fraud_score_psi`), the fraud flag rate, and latency. Alerts fire on PSI above 0.2 for 30 minutes, and when the flag rate exceeds 2%, which is 10× the training base rate. See [DEPLOYMENT.md](DEPLOYMENT.md#monitoring). Every prediction is written to the audit log with the model version and threshold.

## Ethical considerations

- A false alarm inconveniences a legitimate customer. A missed fraud costs money. The current threshold produces about 4 false alarms per 57,000 transactions on the test split.
- Explanations (`/explain`) are available for every decision so a reviewer can see why a transaction was flagged. Because the features are anonymised PCA components, those explanations are useful to analysts but not to customers.
- The dataset contains no demographic attributes, so fairness across customer groups cannot be measured with this data.
