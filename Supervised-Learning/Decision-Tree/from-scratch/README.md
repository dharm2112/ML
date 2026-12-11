# NumPy Decision Trees

From the Decision-Tree directory, run `python from-scratch/decision_tree.py`.

`DecisionTreeClassifierScratch` supports Gini/entropy, `fit`, `predict`, `predict_proba` and `export_text`. `DecisionTreeRegressorScratch` supports squared/absolute error with mean/median leaves. Both accept `max_depth`, `min_samples_split`, `min_samples_leaf` and globally weighted `min_impurity_decrease`.

`impurity(y, criterion)` also exposes classification error for mathematical comparison. `information_gain(y, left_mask, criterion)` computes a local weighted impurity reduction; its default criterion is entropy, but it also works for Gini and regression losses.

The demo splits feature values [1,2,3,4,5,6] at 3.5. Classification predictions for 2.5 and 5.5 are 0 and 1. Regression targets [1,2,2,8,9,10] produce leaf means 1.666667 and 9.

## Read the Code in This Order

1. Compute impurity from target counts or deviations.
2. Enumerate midpoints between distinct feature values.
3. Compute gains and reject children smaller than `min_samples_leaf`.
4. Recurse into the best positive-gain split until a stop condition applies.
5. Traverse rules for new rows and return leaf predictions.
6. Inspect the ASCII `export_text()` visualization.

Gain ties retain the first feature/threshold visited. Class-count ties choose the smallest sorted class. Zero-gain splits are not grown: this simple greedy implementation misses pure XOR solutions. `max_depth=0` intentionally produces a stump; sklearn's depth parameter requires a positive integer or None. Finite 2D numeric features and single-output targets are required.

The code favors readability over efficiency: it recomputes candidate statistics and copies recursive subsets. Use small datasets. Categorical preprocessing, weights, multi-output trees, `max_leaf_nodes`, pruning and optimized split scanning are supplied by the sklearn examples rather than reimplemented here. See [tests](../production/tests/test_scratch.py) for manual arithmetic, controlled sklearn parity and edge cases.
