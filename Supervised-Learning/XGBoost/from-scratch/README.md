# Newton trees from scratch

[newton.py](newton.py) implements the tree search and boosting loop with Python and NumPy. Start with [the hand calculation](../theory/07_Leaf_Weights_and_Split_Gain/README.md) and run this command from the XGBoost directory.

```bash
python from-scratch/newton.py
```

The candidate gains are 6, 12 and 6. The middle split wins and the first predictions are 5, 5, 7 and 7. Follow the code from derivatives to leaf weights, candidate splits, recursion and prediction. The second demonstration trains regression and binary models with missing observations.

Read [lesson 20](../theory/20_From_Scratch/README.md) for the algorithm’s limits and [the tests](../production/tests/test_newton.py) for numerical checks.
