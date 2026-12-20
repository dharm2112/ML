# 16 · Regression

**Goal** — Choose a regression loss.

Half squared loss targets the conditional mean. Its gradient is prediction minus target and its Hessian is one. Absolute loss targets the median and uses a signed gradient away from zero. Its second derivative is zero away from the kink, so specialized updates are needed. Huber clips large residual gradients. Quantile loss penalizes underprediction by α and overprediction by 1−α per unit.

The housing experiment adds area per bedroom and an age band. On 20 held-out houses L2 obtained MAE 5.07 lakhs. The 90th percentile predictions covered 15 of 20 targets. Coverage answers a different question from average error.

## Check the calculation

```python
print(15/20, .9*10, .1*10)
```

75% observed coverage and losses of 9 versus 1 for a ten-unit miss.

[Explore the implementation](../../sklearn/projects.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why might Huber need a larger clipping threshold on this target scale?

[Module guide](../../README.md) · [Previous lesson](../15_Sampling_And_Parallelization/README.md) · [Next lesson](../17_Binary_Classification/README.md)
