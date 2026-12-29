# 09 Data Preprocessing

**Goal** — Choose features, transforms and a metric.

## Design the neighborhood before fitting

An extra dollar and an extra kilometer can change a distance by very different amounts. Remove identifiers, future information and redundant features. Inspect missingness before replacing numeric gaps with training medians. A whole block of identical imputed rows can create a misleading dense patch.

[Preprocessing experiment](../../sklearn/preprocessing.py) masks every tenth amount, imputes it and one-hot encodes channel. Unknown categories map to zeros. Test whether channel alone explains the partition.

| Transformation | Effect |
|---|---|
| StandardScaler | Center and divide by standard deviation. Extreme values influence both. |
| MinMaxScaler | Map the training range to [0,1]. One extreme can compress ordinary observations. |
| RobustScaler | Center by median and scale by interquartile range. Large tails can still dominate. |

The first two choices leave 17% and 2.33% noise respectively. Fewer rejections alone cannot justify the transform.

In many dimensions neighbor distances may become similar. Remove irrelevant columns, compare Manhattan and Euclidean neighborhoods, then test PCA against the original representation. The digits experiment compresses 64 pixels to 20 components and plots just two. PCA prioritizes variance and can discard useful low-variance separation.

**Exercise.** Refit after removing channel and compare assignments with ARI. Keep row order fixed.

[Previous lesson](../08_Advanced_Concepts/README.md) · [Module guide](../../README.md) · [Next lesson](../10_Real_World_Projects/README.md)
