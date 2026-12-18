# 14 · Build the booster yourself

Open [boost.py](../../from-scratch/boost.py). Its only external learner is a CART regressor. NumPy handles initialization, gradients, terminal updates, stage accumulation and inference.

## Follow one training pass

1. Convert X into a finite matrix and require one target per row. Binary log loss expects both 0 and 1.
2. Initialize with the mean, median, chosen quantile or log odds. Create a floating score per row.
3. Compute one direction per row from the current scores. Fit a fresh tree to those directions.
4. Call `apply` to find each row’s terminal node. Recompute the optimal step using original labels and the old scores in that node. Store the steps by node ID.
5. Append the tree and lookup table. Add rate × step to every row, then repeat.

At inference, start with the saved constant and replay those lookup tables. `staged_scores` yields copies so that storing an early result preserves it. `predict_proba` applies the sigmoid only for the binary model. A saturated leaf with effectively zero curvature receives a zero update.

Run `python from-scratch/boost.py`. Check the first two stages against lessons 7 and 8, then examine the generated nonlinear data. The last 100 of 500 independently generated rows are reserved for evaluation. Quantile error uses pinball loss.

The implementation favors readability. It scans a mask per leaf, requires finite dense data, uses fixed hyperparameters and omits multiclass training, weights, early stopping and sparse inputs. The [tests](../../production/tests/test_boost.py) compare actual outputs with sklearn and check derivatives numerically.

## Practice

Add training loss history without modifying the inference loop. For absolute loss, test a leaf with residuals [1,2,30] and verify the median update. Test a refit to ensure old trees disappear.

[Module guide](../../README.md) · [Next lesson](../15_Scikit_Learn/README.md)
