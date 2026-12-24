# 9 · Preprocessing

**Goal** — Choose a representation before measuring density.

A difference of 10,000 dollars can overwhelm a ten-point spending difference. Convert units deliberately. Fit the imputer and scaler on reference data and reuse them for later batches.

| Representation | Effect at ε=0.35 and MinPts=5 on mall rows |
|---|---|
| StandardScaler | Mean and standard deviation scaling gives six groups and 23 noise rows |
| MinMaxScaler | Training ranges mapped to [0,1] give one group with no noise |
| RobustScaler | Median and interquartile scaling gives one group and nine noise rows |

The radius has different meanings in those spaces. These are sensitivity checks. Tune each representation separately before selecting one.

Median imputation can create artificial dense regions. Check missingness indicators and repeated imputed values. Inspect unusual values for unit mistakes before removal, especially if detecting unusual behavior is the goal. Exclude identifiers and redundant features.

The [wide-data experiment](../../outputs/experiments.json) adds 20 irrelevant columns. The original radius leaves every row unassigned. Projection to two principal components recovers five groups at that same radius. PCA can also discard low-variance signal. Verify the result against meaningful original features. For GPS use angular distances instead of standardizing latitude and longitude independently.

## Practice

How would a change from dollars to thousands of dollars affect ε without a scaler?

[Module guide](../../README.md) · [Previous lesson](../08_Advanced_Concepts/README.md) · [Next lesson](../10_Visualization/README.md)
