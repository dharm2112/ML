# 9 · Preprocessing

**Goal** — Choose a meaningful representation.

An income difference of 10,000 dollars contributes 100 million to squared distance. A spending difference of 20 contributes 400. Express income in thousands and the first contribution becomes 100. The units alone can change assignments.

| Transformation | Use | Limitation |
|---|---|---|
| StandardScaler | Center and divide by standard deviation | Extreme values affect both estimates |
| MinMaxScaler | Map the training range to a chosen interval | Outliers can compress most rows |
| RobustScaler | Center by median and use interquartile range | Squared distance can still favor outliers |
| log1p | Compress nonnegative transaction totals | Changes the meaning of distance |
| OneHotEncoder | Represent unordered categories | Large categorical blocks can dominate |

The [production pipeline](../../production/segments.py) selects two numeric columns and fits median imputation and standardization once. The service rejects incomplete requests. For mixed inputs, use separate ColumnTransformer branches with imputation and OneHotEncoder(handle_unknown="ignore"). Check whether averaging one-hot rows is meaningful. A cluster mean then represents proportions.

Remove identifiers, duplicate signals and irrelevant dimensions. Validate extreme values before capping or removing them. Distances in high dimensions can become less distinctive. PCA may remove noise but can discard low-variance separation. Compare the [six Iris representations](../../outputs/experiments.json) with the same seed.

## Practice

Why would refitting a scaler on a one-row request collapse its information?

[Module guide](../../README.md) · [Previous lesson](../08_Evaluation_Metrics/README.md) · [Next lesson](../10_Advanced_Concepts/README.md)
