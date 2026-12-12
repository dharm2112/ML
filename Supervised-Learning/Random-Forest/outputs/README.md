# Generated Outputs

These are actual results from the scripts for fixed seeds and dataset splits. They are not universal benchmarks or evidence of real-world deployment quality.

| Artifact | Meaning / command |
| :--- | :--- |
| [project_metrics.json](project_metrics.json) | Ten-project held-out metrics; module root: `python examples/practical_projects.py` |
| [metrics.json](metrics.json) | Production loan evaluation; `production`: `python -m src.evaluate` after training |
| [expected_predictions.csv](expected_predictions.csv) | 100 loan test rows with actual/predicted labels and approval probabilities |
| [rf-loan-v1.metadata.json](rf-loan-v1.metadata.json) | Model/schema versions, environment, parameters and training CSV hash; `python -m src.train` |
| [monitoring.json](monitoring.json) | Batch drift and labeled performance report; `python -m src.monitor` |
| [shap_explanations.json](shap_explanations.json) | Three rows' baseline, probability, contributions and reconstruction errors; `python -m src.explain` |

The model file `rf-loan-v1.joblib` is local and Git-ignored. Train it first on a fresh checkout. The project loan search differs from the production search, so their metrics can differ; neither result is substituted for the other.

## Seven Figures

From the module root, run `python outputs/visualizations/generate_plots.py`:

- [Individual trees](visualizations/individual_trees.png): complete depth-two trees from a small illustrative forest.
- [Decision boundaries](visualizations/decision_boundaries.png): fitted-data illustration of a single tree and a regularized forest.
- [Tree count](visualizations/tree_count.png): CV accuracy with fold-standard-deviation bars, not confidence intervals.
- [Max features](visualizations/max_features.png): candidate-feature choices compared on training CV.
- [Feature importance](visualizations/feature_importance.png): training MDI and holdout permutation score changes for a frozen model.
- [PDP and ICE](visualizations/pdp_ice.png): average and individual curves on independent synthetic regression features.
- [Regression aggregation](visualizations/regression_aggregation.png): five individual trees and the mean of the full forest at a fixed second feature.

Plots are intuition/validation aids; fitted-data pictures are not held-out accuracy estimates. Runtime timings are printed rather than committed because they depend on machine load. Small floating differences can occur across library versions; recorded metadata identifies the environment used for the production outputs.
