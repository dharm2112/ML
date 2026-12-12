# Pure NumPy Random Forest

Run `python from-scratch/random_forest.py` from the Random-Forest directory. No sklearn tree or forest is used by the implementation.

`tree.py` is a local adaptation of the repository's NumPy Decision Tree: at every split-search node it draws a fresh candidate-feature subset. `random_forest.py` creates bootstrap samples, fits trees, stores them, aligns class probabilities, aggregates predictions and computes OOB outputs.

| Object/API | Role |
| :--- | :--- |
| `bootstrap_indices(n,size,rng)` | Sample with replacement and return the OOB complement |
| `RandomForestClassifierScratch` | `fit`, `predict_proba`, probability-average `predict`, hard-vote `predict_hard` |
| `RandomForestRegressorScratch` | `fit`, arithmetic-mean `predict` |
| `estimators_` | Fitted NumPy trees, each with `export_text()` |
| `bootstrap_indices_`, `oob_indices_` | Per-tree sampled and excluded row positions |
| `feature_subsets_` on each tree | Candidate feature sets examined at its nodes |
| `oob_counts_`, `oob_coverage_` | Number of eligible trees per row and covered fraction |
| `oob_decision_function_` | Class probabilities; NaN for uncovered rows |
| `oob_prediction_` | Regression estimates; NaN for uncovered rows |
| `oob_score_` | Covered-row accuracy or R² when defined |

Parameters: `n_estimators`, `max_depth`, `max_features` (None, sqrt, log2, integer or fraction), `bootstrap`, `max_samples`, `min_samples_leaf`, `random_state`, `oob_score`. Classifier default candidates are sqrt; regressor default is all features (`1.0`). OOB and max_samples require bootstrapping. Regression uses squared-error trees; the underlying standalone tree also supports absolute error, but the forest wrapper intentionally keeps its interface small.

## Learning Order

1. Inspect a sampled index array and its excluded complement.
2. Inspect candidate features at several tree nodes.
3. Call a tree's `export_text()` to see its rules.
4. Compare individual outputs, hard votes and averaged probabilities.
5. Reconstruct a row's OOB result from only the eligible trees.
6. Run `python examples/scratch_comparison.py` and the tests in `production`.

This readable implementation recomputes split statistics and is intended for small dense finite datasets. It does not implement parallelism, class/sample weights, pruning, sparse/multi-output data or sklearn clone protocol. It stops if sampled features offer no positive valid split; unlike optimized backends, it does not search extra features to recover an unavailable partition. Random streams and float precision differ from sklearn, so general trees/predictions are not promised to match exactly. Controlled deterministic cases and algorithm invariants are tested.
