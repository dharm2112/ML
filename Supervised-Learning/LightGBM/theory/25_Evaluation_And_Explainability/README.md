# 25 · Evaluation And Explainability

**Goal** — Explain one churn prediction.

![Validation and contribution plots](../../outputs/visualizations/churn.png)

Of 31 churn cases the model found 14 and missed 17. It also flagged 8 of 69 non-churners. ROC-AUC was 0.802, trapezoidal PR-AUC 0.622 and average precision 0.631. Compare these with the positive rate of 0.31. The left curve tracks loss by round at fixed sample size. To study sample size, repeat training on increasing fractions with one fixed validation set.

The right chart averages absolute SHAP contributions. Calls rank first by that measure, while monthly charge ranks first by split gain. Native pred_contrib returns a baseline plus feature effects on the raw scale. Row zero has raw score −2.018. Row 56 has the largest absolute probability error. Inspect its inputs before assuming a cause.

## Check the calculation

```python
from math import exp
print(1/(1+exp(2.017596)))
```

About 0.117 after applying the sigmoid to the sum.

[Explore the implementation](../../production/churn.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why would adding contributions directly to a probability be incorrect?

[Module guide](../../README.md) · [Previous lesson](../24_Advanced_Training/README.md) · [Next lesson](../26_Advanced_Concepts/README.md)
