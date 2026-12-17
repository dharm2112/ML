# 17 · Evaluate decisions and explain predictions

Use [the project report](../../outputs/projects.json) and [SHAP code](../../examples/explain.py). The churn model’s test matrix is [[59,10],[17,14]], with actual classes in rows. Accuracy is 73/100, precision 14/24, recall 14/31 and F1 28/55. Inspect both false positives and missed cases before changing thresholds.

ROC-AUC measures ordering across unlike classes. A precision–recall curve shows alert quality against coverage. The report separates trapezoidal PR-AUC (.637) from step-weighted average precision (.645). Log loss penalizes confident mistakes. A positive case assigned probability .1 costs −log(.1)=2.303. Fit calibration on separate folds. Select thresholds using validation costs or a metric such as F₂. Never optimize with the reserved test labels.

Housing MAE averages absolute residuals. MSE averages their squares. For errors [−1,3], MAE=2, MSE=5 and RMSE=√5. With total variation 40, R²=1−10/40=.75. Compare training and validation by round for early stopping, by depth for a validation curve and by row count for a learning curve.

## What drives a prediction?

Weight counts splits. Gain and cover average split improvements and node Hessian mass respectively. Total gain and total cover sum those quantities. With gains 4 and 8, weight is 2, average gain 6 and total gain 12. Features never used can be omitted from native score dictionaries. Permutation importance measures performance degradation when a held-out column is shuffled. The project recomputes engineered features after shuffling.

![SHAP distribution, dependence and individual prediction](../../outputs/visualizations/shap.png)

[Native contributions](../../outputs/importance.json) explain log odds. For test row zero, −.828 − .531 + .605 − .136 − .064 − 1.639 ≈ −2.593. Sigmoid gives .0696. The last matrix column is the baseline. The script verifies additivity for every row. Read the summary across customers, the dependence plot by support calls and the waterfall for one customer. These attributions depend on the fitted model and its background assumptions. They cannot establish causes.

## Practice

Find the largest positive contribution to the first prediction. Explain why changing tenure can affect both its own contribution and that of calls per month.

[Course guide](../../README.md) · [Next lesson](../18_Advanced_Concepts/README.md)
