# 15 · AdaBoost Regression

**Goal** — Compute the AdaBoost.R2 weighted median.

Exact matches are rare for continuous targets. AdaBoost.R2 draws a weighted bootstrap sample, fits a regressor, then scores every original row. Divide absolute residuals by their maximum to get linear losses in [0,1]. A zero maximum indicates a perfect fit.

With residual magnitudes [1,0,4] and equal weights the losses are [0.25,0,1]. Their weighted mean ε is 5/12. Set β = ε/(1−ε) = 5/7. At learning rate one the vote is ln(1/β) ≈ 0.336. Multiply each sample weight by β raised to 1−loss, then normalize. The hardest row retains its raw weight. Reject weak rounds with ε ≥ 0.5.

For predictions [50,60,150] with vote weights [0.3,0.5,0.2], cumulative weight first reaches half at 60. This weighted median limits the influence of the 150 prediction.

## Practice

Compute the weighted mean and compare it with 60. Try squared loss in [housing](../../sklearn/projects.py).

[Module guide](../../README.md) · [Previous lesson](../14_Multiclass_AdaBoost/README.md) · [Next lesson](../16_From_Scratch/README.md)
