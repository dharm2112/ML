# 17 · Evaluate and interpret predictions

The [Wine experiment](../../examples/evaluation.py) turns cultivar 0 into the positive class. All models share a stratified holdout. Training folds use a custom F₂ scorer. Logistic regression reached 44/45 correct, compared with 43/45 for boosting and the forest. A tree reached 42/45 but had much higher log loss. [Inspect fold scores](../../outputs/wine.json).

## Read the metrics

- Classification accuracy counts correct rows. Precision is TP/(TP+FP), recall is TP/(TP+FN), and F1 = 2TP/(2TP+FP+FN). F₂ weights recall more heavily. The fraud example with TP=1, FP=1, FN=2 gives precision 0.5, recall 1/3 and F1 0.4.
- ROC-AUC measures ranking across positive–negative pairs. Precision–recall curves reveal how workload changes as recall rises. Log loss averages the negative log probability of the true class. Calibration learns a score-to-probability mapping on separate folds. Threshold selection then turns a probability into a decision using validation costs.
- Regression MAE averages absolute residuals. MSE averages squares and RMSE restores target units. R² = 1 − SSE/Σ(y−ȳ)² compares against a constant mean and can be negative. Inspect the largest errors and group them by feature ranges.

![Wine ranking, permutation importance, partial dependence and learning curve](../../outputs/visualizations/interpretation.png)

Permutation importance shuffles a held-out column and measures lost score. Correlated predictors can substitute for one another. Partial dependence replaces a feature across rows and averages predictions, potentially creating unrealistic combinations. SHAP allocates a prediction’s difference from a reference value among features by averaging marginal contributions across coalitions. State the reference and output scale. None of these establishes causality.

A learning curve varies sample count. A validation curve varies a setting such as tree depth or stage count. Look for a large fit gap or two low plateaus.

## Practice

Compare calibrated and uncalibrated log loss with identical accuracy. Use the saved fraud matrix to calculate the accuracy of the always-negative classifier and explain why it is inadequate.

[Module guide](../../README.md) · [Next lesson](../18_Advanced_Concepts/README.md)
