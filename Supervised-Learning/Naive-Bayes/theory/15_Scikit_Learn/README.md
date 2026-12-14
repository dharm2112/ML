# 15 · Use scikit-learn

[Run the five estimators](../../sklearn/nb_demo.py) and inspect how the fitted attributes relate to the previous calculations.

| Operation | Meaning |
|---|---|
| `fit(X, y)` | Estimate parameters from a fresh dataset |
| `predict(X)` | Return original labels |
| `predict_proba(X)` | Return one column per entry of `classes_` |
| `predict_log_proba(X)` | Return normalized scores in log space |
| `partial_fit(X, y, classes=...)` | Update sufficient statistics with another batch |

`class_count_` stores effective training counts. Discrete models such as MultinomialNB expose `class_log_prior_`, `feature_count_` and `feature_log_prob_`. Exponentiating MultinomialNB’s latter table yields term distributions. Complement weights require the interpretation from lesson 11. GaussianNB exposes `theta_`, `var_` and `class_prior_`. CategoricalNB stores per-feature `category_count_` tables.

For MultinomialNB, `fit_prior=False` makes classes equally likely unless explicit `class_prior` values are provided. GaussianNB takes `priors`. Compare settings using validation folds. Persist the fitted pipeline so token indices stay aligned on reload.

## Try it yourself

For a short message compare exp(predict_log_proba) with predict_proba. Use [the streaming example](../../examples/advanced.py) to find the first batch containing spam.

[Module guide](../../README.md) · [Next lesson](../16_Model_Evaluation/README.md)
