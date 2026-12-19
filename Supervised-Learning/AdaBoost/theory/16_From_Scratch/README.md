# 16 · From Scratch

**Goal** — Implement discrete boosting in NumPy.

Run `python from-scratch/boost.py`. Read [the implementation](../../from-scratch/boost.py) from stump to fit to decision_function.

```python
import numpy as np
from boost import Boost

x = np.arange(1, 6)[:, None]
model = Boost(rounds=3).fit(x, [-1, -1, 1, -1, 1])
print(model.steps[0], model.weights[1])
print(model.predict([[3], [4]]))
```

Run the snippet inside from-scratch. The feature matrix has shape (5,1), while labels and weights each have shape (5,). A column of labels would silently broadcast against a vector into a 5×5 array, so fit validates shape. The first tuple contains feature 0, cut 2.5 and sign +1. The two predictions are +1 and −1.

This implementation accepts finite numeric features and signed binary targets. It keeps the first rule on an exact tie.

## Practice

Set rate to 0.5. Compare the missed sample's weight against lesson 8.

[Module guide](../../README.md) · [Previous lesson](../15_AdaBoost_Regression/README.md) · [Next lesson](../17_Scikit_Learn/README.md)
