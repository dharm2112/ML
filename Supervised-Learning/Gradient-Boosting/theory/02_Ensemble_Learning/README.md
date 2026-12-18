# 2 · Combining models

A weak learner captures a small amount of signal. In binary boosting theory it may have only a small edge over chance. A strong ensemble combines many useful contributions. The gain depends on how their errors relate.

## Four ways to combine evidence

| Method | What gets fitted | How predictions combine |
|---|---|---|
| Bagging | Independent fits on bootstrap samples | Average outputs or votes |
| Random forest | Bagged trees with randomized split features | Average numeric outputs or class probabilities |
| Boosting | A sequence of corrections or reweighted fits | Weighted sum of contributions |
| Stacking | Base models plus a second model trained on out-of-fold outputs | Learned combination |

A homogeneous ensemble repeats one learner family. A heterogeneous one can mix neighbors, trees and linear models. [vote.py](../../examples/vote.py) trains those three families on Iris. Hard voting counts winning labels. Soft voting averages probabilities in a shared class order. Given positive probabilities 0.51, 0.51 and 0.02, hard voting chooses positive. Soft voting averages to 0.347 and chooses negative. Calibrated probabilities make the soft rule more meaningful.

For B equally variable estimators with variance v and common pairwise correlation ρ, the average has variance v[ρ+(1−ρ)/B]. Derive this by summing B variances and B(B−1) covariances, then dividing by B². Correlated errors limit bagging. Boosting can reduce systematic bias with successive weak fits but can also increase variance.

A stump has one split. Adding many stumps builds an additive function of individual features. Depth two lets a second split depend on the first. Classic AdaBoost raises the relative weight of misclassified examples. Gradient boosting takes its next targets from the loss derivative.

## Practice

Calculate the variance of 10 averaged estimators when v = 4 and ρ = 0.25. Verify 1.3. Compare the Iris voting results and explain why stacking needs out-of-fold features.

[Module guide](../../README.md) · [Next lesson](../03_Gradient_Descent_Fundamentals/README.md)
