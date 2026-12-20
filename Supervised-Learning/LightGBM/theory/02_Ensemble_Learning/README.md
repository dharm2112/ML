# 2 · Ensemble Learning

**Goal** — Trace an additive correction.

A weak tree predicts a correction to the current score. Hold the previous trees fixed and update Fₜ = Fₜ₋₁ + ηfₜ. For half squared loss the negative gradient is y−F, the familiar residual. Other objectives supply different targets.

With prices [2,4,8,10], the mean 6 minimizes constant squared loss. Residuals are [−4,−2,2,4]. An unregularized stump predicts the mean residual on each side, −3 and +3. With learning rate 0.5 the next scores move halfway. Later rounds see different residuals.

## Check the calculation

```python
print([6 + .5 * v for v in [-3, -3, 3, 3]])
```

[4.5, 4.5, 7.5, 7.5] before leaf regularization.

[Explore the implementation](../../from-scratch/histogram.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why would doubling the rounds and halving the rate change later splits?

[Module guide](../../README.md) · [Previous lesson](../01_Introduction/README.md) · [Next lesson](../03_Architecture/README.md)
