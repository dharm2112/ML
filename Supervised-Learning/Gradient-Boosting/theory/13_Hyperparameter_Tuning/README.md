# 13 · Tune without leaking the test set

Choose the score first. A house-price team may care about absolute currency error. A churn model used to forecast volumes needs useful probabilities. A fraud queue may prioritize recall. Training loss determines the gradients, while validation scoring selects configurations.

1. Set aside test data. Use shuffled K-fold for independent regression rows and stratified folds for classification. Use grouped or chronological splits when observations share customers or time.
2. Put learned imputers and encoders inside the pipeline. Every fold learns its own preprocessing from its training subset.
3. Start with a depth and leaf budget. Search learning rate with stage count. Then test row and feature sampling, pruning and the loss. Avoid trying every combination of weakly justified settings.
4. Compare the chosen configuration with a default model on the reserved data. Use nested CV when you need a cross-validated estimate of the entire selection process.

[Housing GridSearchCV](../../examples/projects.py) evaluates 3 losses × 2 depths × 2 rates × 2 stage counts = 24 combinations. Three folds require 72 fits before refitting the winner. Because sklearn maximizes scores, negate negative MAE to report a positive error. [Churn RandomizedSearchCV](../../production/churn/train.py) samples eight choices from a 24-combination grid.

`loss` controls the ensemble objective. A tree split criterion scores partitions of pseudo-residuals. The locally tested scikit-learn 1.4.2 supports `friedman_mse`. The [current regressor signature](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html) marks `criterion` deprecated, so the scripts leave it unset.

## Practice

Replace the housing scoring rule with negative MSE. Compare the winning parameters using training folds. Explain how the squared penalty changes the influence of high-price errors.

[Module guide](../../README.md) · [Next lesson](../14_From_Scratch/README.md)
