# Saved results

| Result | Reproduce |
|---|---|
| [Library agreement, 64 partitions, Iris and thresholds](experiments.json) | `python sklearn/experiments.py` |
| [Ward profiles and subsample agreement](mall.json) | `python production/train.py` |
| [Merge steps](visualizations/walkthrough.png), [five methods](visualizations/linkages.png) and [mall assignments](visualizations/mall.png) | `python examples/plots.py` after training |
| [Text and synthetic evaluation](projects.json), [documents](visualizations/documents.png) and [heatmap](visualizations/expression.png) | `python examples/projects.py` |
| [Service latency, memory and shift](profile.json) | `python examples/profile.py` after training |

Timing uses 30 warm calls with input validation and preprocessing. HTTP transport is excluded. Resident memory includes Python and loaded libraries. Group numbers and timing may vary by environment.
