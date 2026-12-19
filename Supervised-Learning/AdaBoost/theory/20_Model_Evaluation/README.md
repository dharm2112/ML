# 20 · Model Evaluation

**Goal** — Read a confusion matrix and two learning curves.

The [loan report](../../outputs/loans.json) has actual classes on rows and predicted classes on columns. TN = 63, FP = 15, FN = 17 and TP = 55. Precision is 55/70, recall is 55/72 and F1 is 110/142. Accuracy is 118/150.

ROC-AUC measures ranking across thresholds. Precision-recall curves reveal how many positives are recovered at a given precision. Trapezoidal PR-AUC (0.7639) and stepwise average precision (0.7636) use different integration rules. Tree impurity importance can favor features with many possible cuts. Compare with held-out permutation importance before interpreting it.

![Stage and sample curves](../../outputs/visualizations/curves.png)

The left plot adds trees to a fixed sample. The right increases sample size at fixed capacity. Both use only the training partition. For housing, MAE averages absolute errors, RMSE penalizes large misses more and R² compares squared errors with a constant mean predictor.

## Practice

Calculate specificity and explain why accuracy alone can hide missed positives.

[Module guide](../../README.md) · [Previous lesson](../19_Hyperparameter_Tuning/README.md) · [Next lesson](../21_Overfitting_And_Limitations/README.md)
