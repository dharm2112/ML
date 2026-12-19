# 22 · Advanced Theory

**Goal** — Bound training error using margins.

A mistake has signed margin yF ≤ 0, so its exponential loss is at least one. The average mistake indicator is bounded by mean exponential loss. Starting from zero votes, the loss ratios telescope to give

$$\widehat R \leq \prod_t Z_t = \prod_t \sqrt{1-4\gamma_t^2} \leq \exp(-2\sum_t\gamma_t^2),$$

where γ = 0.5−ε for exact unshrunk binary steps with 0 < ε < 0.5. The last inequality uses ln(1−u) ≤ −u. Ten rounds at error 0.3 yield the product 0.9165¹⁰ ≈ 0.418.

A normalized margin divides yF by the sum of absolute votes. Small positive margins indicate fragile correct decisions. Generalization also depends on sample size and hypothesis complexity. The training bound alone cannot certify test accuracy.

At margin −5 exponential loss is about 148 while logistic loss ln(1+exp(5)) is about 5. Confidence-rated rules allow variable magnitudes within a tree. Their scores still need calibration checks.

## Practice

Explain how margins can change after training accuracy reaches 100%.

[Module guide](../../README.md) · [Previous lesson](../21_Overfitting_And_Limitations/README.md) · [Next lesson](../23_Projects/README.md)
