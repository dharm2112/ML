# Experiments

Run from the [module root](../README.md#quick-start).

| Command | Result |
|---|---|
| `python examples/projects.py` | [Cluster short texts and regenerate the synthetic expression matrix and heatmap](projects.py) |
| `python production/train.py` | [Select a Ward cut and save the mall bundle](../production/train.py) |
| `python examples/plots.py` | [Plot the merge sequence, five linkages and mall disagreements](plots.py) after training |
| `python examples/profile.py` | [Measure local scoring and replay a shifted batch](profile.py) after training |

The project script regenerates datasets/expression.csv. Keep other datasets in separate files.
