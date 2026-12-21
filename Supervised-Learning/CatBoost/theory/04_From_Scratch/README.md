# 4 · From Scratch

**Goal** — Implement the prefix encoder and tree loop.

Run `python from-scratch/ordered.py` from CatBoost. Read the functions in this order.

| Function | What to trace |
|---|---|
| encode | Read prior sums and counts, emit a value, then update with the current target. Save the final lookup for inference. |
| route | Apply each shared test and append its bit to the leaf index. |
| tree | Try midpoints between distinct values. Sum residuals by leaf, divide by count plus L2 and compare penalized squared errors. |
| TinyBoost.fit | Start at the mean, fit residuals, shrink the update and retain the rules. |
| TinyBoost.predict | Look up training statistics, fall back to 0.5 for an unseen key and add the stored corrections. |

The four ages [21,22,20,23] start at mean target 0.5. The first level asks age > 20.5. The second asks age > 21.5. Slot 1 is impossible because an age cannot be ≤20.5 and >21.5. The first leaf has residual −0.5 and one row. With λ=1 its value is −0.25.

Run [the comparison](../../examples/advanced.py) with `python examples/advanced.py`. The NumPy regressor uses one fixed prefix order and ordinary residual boosting. It omits native ordered gradient estimation, multiple permutations, categorical combinations and optimized scoring. On 40 synthetic holdout rows the teaching MSE was 0.1070 and native Ordered MSE was 0.1018. These are squared-loss scores on binary labels, not calibrated probabilities.

## Check the calculation

```python
print([.5 + .3*w for w in [-.25, 0, .25, 0]])
```

The first tree gives slot scores 0.425, 0.5, 0.575 and 0.5. Only occupied slots contribute to training.

[Explore the implementation](../../examples/advanced.py)

## Practice

Change the third label. Which prefix values can change? Check the test named test_future_labels.

[Module guide](../../README.md) · [Previous lesson](../03_Internal_Working/README.md) · [Next lesson](../05_Classification/README.md)
