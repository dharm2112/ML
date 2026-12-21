# 5 · Classification

**Goal** — Train binary and multiclass classifiers.

Run `python production/churn.py`. The shared features function orders tenure, monthly charge, support calls and contract. CatBoostClassifier receives cat_features=["contract"]. Missing contracts become "__missing__". Numeric NaNs remain numeric missing values. Use the same representation at prediction time.

The binary model minimizes Logloss. predict_proba returns columns in classes_ order. For labels 0 and 1, column 1 gives the estimated positive probability. The first test customer's raw score was −1.4283. Applying the sigmoid maps it to about 0.193. A 0.5 cutoff predicts no churn.

For more than two classes, MultiClass uses a score per class. Exponentiate scores after subtracting the maximum and normalize to sum to one. The Iris example in `python sklearn/projects.py` predicted 35 of 38 labels correctly. Use classes_[argmax] when class names differ from their indices.

For imbalance, compare class weights against an unweighted baseline and choose thresholds on validation rows. Reassess calibration if probabilities drive decisions.

## Check the calculation

```python
from math import exp
print(round(1/(1+exp(1.4283)), 3), 35/38)
```

The churn probability is 0.193. The second number is Iris accuracy, a different quantity.

[Explore the implementation](../../production/churn.py)

## Practice

Why can class weighting change both the ordering and calibration of predicted scores?

[Module guide](../../README.md) · [Previous lesson](../04_From_Scratch/README.md) · [Next lesson](../06_Regression/README.md)
