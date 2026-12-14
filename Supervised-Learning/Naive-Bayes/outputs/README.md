# Reproducing the results

- [Project comparisons](projects.json) come from `python examples/projects.py` at the module root. Each matrix uses the reported class order, true rows and predicted columns. CV scores come from the training partition.
- [Spam report](metrics.json) and [held-out predictions](expected_predictions.csv) come from [the tuned pipeline](../production/README.md). Its selected α was 0.5. The count baseline in the projects file uses α = 1.
- Run `python examples/plots.py` to regenerate [Iris densities](visualizations/gaussian.png), [additive smoothing](visualizations/smoothing.png), [spam predictions](visualizations/spam.png), [ranking curves](visualizations/ranking.png) and [learning curves](visualizations/learning.png).

These are snapshots from scikit-learn 1.4.2. Scores and random splits can vary across dependency versions. The two text holdouts contain only 12 and 10 messages respectively.
