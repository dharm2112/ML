# Gradient Boosting results

Run the commands from the Gradient-Boosting folder to regenerate the linked results. Timings and scores can vary by machine and library version.

| Command | Saved results |
|---|---|
| `python examples/stages.py` | [Sequential corrections](visualizations/stages.png) |
| `python examples/descent.py` | [Gradient updates](visualizations/descent.png) |
| `python examples/losses.py` | [Losses and gradients](visualizations/losses.png) |
| `python sklearn/classic.py` | [Regularization curves](visualizations/regularization.png) |
| `python examples/benchmark.py` | [Classic and histogram benchmark](benchmark.json) |
| `python examples/evaluation.py` | [Wine metrics](wine.json), [boundaries](visualizations/boundaries.png) and [interpretation](visualizations/interpretation.png) |
| `python examples/projects.py` | [Housing, fraud and churn results](projects.json) and [churn model metadata](../production/models/churn-gb-v1.json) |

Return to the [learning path](../README.md#learning-path).
