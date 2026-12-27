# 9 · Preprocessing

**Goal** — Choose distance units before fitting.

Income in dollars can dominate a spending score from 1 to 100. Select useful features and remove identifiers before comparing neighborhoods.

| Transformation | Interpretation | Mall groups and noise |
|---|---|---|
| StandardScaler | Center by mean and divide by standard deviation | 3 groups, 113 noise |
| MinMaxScaler | Map training ranges to the unit interval | 4 groups, 110 noise |
| RobustScaler | Center by median and divide by interquartile range | 3 groups, 116 noise |

These are [sensitivity checks](../../outputs/experiments.json) with the same Xi settings. Median imputation can create ties or artificial piles of observations. Inspect missingness before replacing values. Keep unusual but valid observations when investigating anomalies.

Adding 20 irrelevant features to two standardized variables made the example collapse into one group. Projecting that matrix onto two principal components produced three groups again. PCA can lose low-variance signals, so compare membership rather than relying on group counts.

For locations, convert latitude and longitude to radians and use haversine distance. For transaction magnitudes, log1p compresses right-skewed nonnegative features. Always preserve the fitted transformation when adding new batches.

## Practice

Why would independent standardization of latitude and longitude change the geographic meaning of a kilometer?

[Module guide](../../README.md) · [Previous lesson](../08_Advanced_Concepts/README.md) · [Next lesson](../10_Visualization/README.md)
