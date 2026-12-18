# Build the boosting loop

Read [lesson 14](../theory/14_From_Scratch/README.md), then run `python from-scratch/boost.py` from the Gradient-Boosting folder.

In [boost.py](boost.py), follow the initial prediction, the negative gradient, the tree fit and the leaf update. Scikit-learn supplies the base tree. The loop supports squared, absolute, quantile and binary log loss.

Compare the first two updates with your hand calculations, then inspect the [numerical and scikit-learn comparisons](../production/tests/test_boost.py). Continue to [classic boosting](../sklearn/README.md).
