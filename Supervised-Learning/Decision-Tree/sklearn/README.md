# Scikit-learn Decision Trees

Run `python sklearn/decision_tree.py` from the Decision-Tree directory. It fits a depth-limited Iris classifier, prints predictions, probabilities, accuracy, depth, leaf count, importances and rules, and saves `outputs/iris_tree.txt`. Run the visualization generator for `plot_tree()` output. The housing project uses `DecisionTreeRegressor`.

## API Guide

| API | Meaning |
| :--- | :--- |
| `fit(X, y)` | Learn split rules and leaf summaries |
| `predict(X)` | Class labels or regression values |
| `predict_proba(X)` | Class probabilities in `classes_` order; a list for multi-output classification |
| `score(X, y)` | Classifier accuracy or regressor R² |
| `get_depth()` | Maximum root-to-leaf edge count |
| `get_n_leaves()` | Number of terminal regions |
| `feature_importances_` | Normalized training impurity reductions by feature |
| `plot_tree(model, ...)` | Matplotlib structure visualization; no Graphviz installation needed |
| `export_text(model, ...)` | Human-readable rules |
| `apply(X)` / `decision_path(X)` | Leaf IDs / visited-node indicators |
| `cost_complexity_pruning_path(X,y)` | Effective alphas and total leaf impurities |

## Important Parameters

| Parameter | Meaning and caution |
| :--- | :--- |
| `criterion` | Classifier: `gini`, `entropy`, `log_loss`; regressor: `squared_error`, `absolute_error`, `friedman_mse`, `poisson`. This module exercises Gini, entropy, squared and absolute error. Poisson requires suitable nonnegative targets. |
| `splitter` | `best` searches best available splits; `random` considers random split candidates. It does not mean randomized train/test splitting. |
| `max_depth` | Positive integer depth limit or None |
| `min_samples_split` | Minimum rows to consider splitting; integers or fractions in sklearn |
| `min_samples_leaf` | Minimum rows per child; integers or fractions in sklearn |
| `max_features` | How many features to consider at each split; None considers all, other options include integers/fractions, `sqrt`, `log2` |
| `max_leaf_nodes` | Best-first leaf-count limit |
| `min_impurity_decrease` | Minimum globally weighted decrease required for a split |
| `ccp_alpha` | Nonnegative cost-complexity pruning strength |
| `class_weight` | Classification class weights, e.g. `balanced`; not available for regressors |
| `random_state` | Reproducible tie-breaking/feature randomness, not immunity to data instability |

Scikit-learn processes dense tree inputs as float32. Exact threshold-boundary behavior can differ from the float64 educational implementation. Mixed-data pipelines use `ColumnTransformer`, imputation and one-hot encoding; transformed feature names must be used to explain the inner tree. Our production explanation follows the estimator's float32 comparisons.

Avoid confusing `GridSearchCV.score` with estimator `score`: a search object uses its configured scorer (such as macro F1), while the tree classifier alone scores accuracy. Our baseline comparisons explicitly use classifier accuracy for both models.
