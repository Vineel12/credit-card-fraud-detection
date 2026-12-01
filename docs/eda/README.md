# Exploratory data analysis

Regenerate every chart with:

```bash
python scripts/eda.py          # needs data/raw/creditcard.csv; the SHAP chart also needs a trained model
```

## Correlation heatmap

`V1`–`V28` are PCA components, so they are uncorrelated with each other by construction. Only `Time` and `Amount` correlate with some of them.

![Correlation heatmap](correlation_heatmap.png)

## PCA projection

Standardised features projected onto 2 dimensions. All 492 frauds are shown, plus a 20,000-row sample of legitimate transactions. Most frauds lie well away from the legitimate cluster, which is why tree models separate them well. Frauds inside the legitimate cluster are the hard cases.

![PCA projection](pca_projection.png)

## Amount by class

Fraud skews towards very small amounts. **24% of frauds are between $0.90 and $1.10 and 5.5% are $0**, compared with 5.8% and 0.6% of legitimate transactions. That pattern is typical of card testing, where small charges check that a stolen card works. The median fraud is $9.25 against $22.00 for legitimate transactions.

![Amount by class](amount_by_class.png)

## Feature importance (model v2.0)

Mean absolute SHAP value per feature. `V14` and `V4` dominate, followed by `V10` and `V12`. `Amount` ranks 10th.

![SHAP importance](shap_importance.png)
