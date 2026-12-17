# 16 · Categorical predictors

The churn feature contract can be monthly, annual or two_year. A numeric encoding 0,1,2 treated as continuous imposes ordered thresholds. One-hot encoding creates separate indicators. An ordinal mapping is defensible when a meaningful order exists. Label encoding the target is a separate operation.

Native categorical training passes pandas category columns with `enable_categorical=True` and histogram construction. A native matrix can instead identify columns through `feature_types` such as ["q","c"]. An equality test separates one category. A partition split assigns a set of categories to one child. Sorting categories by leaf statistics reduces the search over possible subsets.

Three contract levels fall below the default threshold of four. [Our pipeline](../../production/src/preprocessing.py) uses max_cat_to_onehot=2 to exercise partitioning. max_cat_threshold limits partition candidates. Held-out log loss was .509 for the one-hot baseline, .505 for the native baseline and .511 for the searched native candidate. Search can overfit validation folds.

## Keep meanings stable

[Recent Python releases](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html) support automatic recoding in compatible dataframe workflows. A new category is still different from a known category with a different integer code. This service records allowed categories, checks them before conversion and preserves nulls for learned defaults. Unknown labels return 422. Never silently convert an invalid string to missing. Save models in JSON or UBJSON and retain preprocessing code and category metadata.

## Practice

Change the order of incoming columns and compare predictions. Submit an unknown contract and a null contract separately. Explain why only one should reach the model.

[Course guide](../../README.md) · [Next lesson](../17_Model_Evaluation/README.md)
