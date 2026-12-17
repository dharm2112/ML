# Experiments and projects

Complete the [module setup](../README.md#quick-start) and run each command from the XGBoost directory. The last two examples read the bundled churn model. To rebuild it, follow the [production guide](../production/README.md).

| Command | What to inspect |
|---|---|
| `python examples/compare.py` | Compare three ensembles at one, five and thirty trees. |
| `python examples/splits.py` | Compare exact and histogram splits, imputation and sparse text. |
| `python examples/experiments.py` | Measure how regularization and sampling change validation loss. |
| `python examples/advanced.py` | Check custom derivatives, constraints, multiple outputs and censored times. |
| `python examples/benchmark.py` | Time CPU tree methods. Add `--cuda` for a GPU comparison. |
| `python examples/projects.py` | Evaluate housing, fraud and ranking, then include the saved churn evaluation. |
| `python examples/explain.py` | Verify TreeSHAP additivity and explain the first churn prediction. |

The scripts overwrite their corresponding [saved outputs](../outputs/README.md). Read [lesson 23](../theory/23_Projects/README.md) for project-specific exercises.
