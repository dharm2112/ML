# 08 Advanced Concepts

**Goal** — Distinguish outliers, soft membership and prediction.

## Three questions about one point

- **How firmly is it assigned?** Read probabilities_ for the selected label.
- **Which alternatives look plausible?** Use all_points_membership_vectors on a fitted model with prediction data. A vector such as [0.35, 0.30] shares support between two branches and leaves 0.35 outside them. Avoid interpreting these weights as calibrated outcome probabilities.
- **Is it locally unusual?** GLOSH compares local density with denser structure in the hierarchy. High values deserve inspection. A noise label alone provides no rank.

## Tomorrow's observations

```python
from hdbscan import approximate_predict
labels, strengths = approximate_predict(model, X_new)
```

Use the same fitted transformations and column order. This operation attaches points to a fixed hierarchy. A thousand nearby new points may all be rejected. A joint refit could discover a new group and change old assignments. Compare old and new versions on shared rows before replacing the service.

**Practice.** Run the notebook and change days_since. At what value does the first customer's assignment change? Repeat with another customer and explain the difference.

[Open the notebook](prediction.ipynb)

[Previous lesson](../07_Evaluation_Metrics/README.md) · [Module guide](../../README.md) · [Next lesson](../09_Data_Preprocessing/README.md)
