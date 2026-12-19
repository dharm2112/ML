# 18 · Advanced Implementation

**Goal** — Keep preprocessing inside cross-validation.

Read [pipeline and train](../../production/loan.py). Three raw columns pass through a ColumnTransformer. A FunctionTransformer adds monthly debt divided by monthly income. Income 4800 and debt 1200 yield 0.25. Output order is income, debt, history and debt share.

The pipeline receives raw rows in every fold. This ratio is deterministic. Any later learned imputation must also fit within the folds. Stratification keeps class proportions similar. A fixed seed reproduces the split and tree randomness.

Run `python production/train.py` and then `python production/predict.py`. The saved pipeline includes its transformation. Keeping debt_share in an importable module allows a fresh process to resolve it during loading.

## Practice

Reverse the input dictionary order. Verify the [reload test](../../production/tests/test_ada.py) still passes.

[Module guide](../../README.md) · [Previous lesson](../17_Scikit_Learn/README.md) · [Next lesson](../19_Hyperparameter_Tuning/README.md)
