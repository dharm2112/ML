# 8 · Evaluation

**Goal** — Explain errors and feature contributions.

At a 0.5 cutoff the churn confusion matrix has TN=68, FP=1, FN=19 and TP=12. Accuracy is (68+12)/100. Precision is 12/13 and recall is 12/31. Their harmonic mean F1 is 24/44. ROC-AUC 0.849 measures ranking. Log loss 0.486 penalizes confident mistakes. Review row 56, the largest absolute probability error.

![Validation loss and feature contributions](../../outputs/visualizations/learning.png)

The first curve varies tree count, holding the sample fixed. Validation loss selects the stopping point. To diagnose whether more data helps, vary the training sample size separately.

## Three importance measures

- PredictionValuesChange summarizes how much predictions change across splits involving each feature. Calls rank first here.
- LossFunctionChange estimates the metric effect of removing each feature using an evaluation dataset. It can be negative. Calls also lead on this test set.
- SHAP distributes each raw prediction relative to a baseline. Contract narrowly leads by mean absolute contribution. Individual effects can have either sign.

![Partial dependence on charge](../../outputs/visualizations/dependence.png)

For every grid value replace the charge in all test rows, predict and average. This can create implausible feature combinations if variables are correlated. The curve describes the fitted model and cannot establish causation.

## Check the calculation

```python
base = -.838027
effects = [-.468756, .393821, -.368465, -.146891]
print(round(base + sum(effects), 4))
```

The rounded contributions reconstruct the first raw score, −1.4283. Apply the sigmoid only after summation.

[Explore the implementation](../../examples/plots.py)

## Practice

Why might the feature with the largest average contribution differ from the feature that most affects log loss?

[Module guide](../../README.md) · [Previous lesson](../07_Hyperparameter_Tuning/README.md) · [Next lesson](../09_Advanced_Concepts/README.md)
