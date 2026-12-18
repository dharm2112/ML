# 16 · Histogram gradient boosting

Searching many distinct thresholds repeatedly is expensive. Histogram learners learn feature cut points on training data and store compact bin indices. A node accumulates counts, gradients and curvature per bin. Prefix sums then evaluate possible boundaries without sorting all values again.

Consider values [1,2,3,9,10] and bins [1–3,4–7,8–10]. For gradients [1,1,−1,−2,−1], histogram sums are [1,0,−3]. Splitting after the first bin gives left sum 1 and right sum −3. Values 1 and 2 can no longer be separated. This is the speed–resolution trade-off.

## A measured comparison

[benchmark.py](../../examples/benchmark.py) creates 12,000 rows per task and trains on 10,200. It compares 30 stages at depth three with matching minimum leaf support. Both runs disable internal early stopping for the comparison. See [the snapshot](../../outputs/benchmark.json).

| Task | Classic | Histogram |
|---|---|---|
| Classification | 0.884 accuracy | 0.870 accuracy |
| Regression | 0.820 R² | 0.820 R² |

The report includes fit seconds and peak allocations traced by tracemalloc. Native allocations may be invisible and tracing adds overhead. This is a single local experiment.

Use `max_iter` for rounds, `max_bins` for resolution, `max_leaf_nodes` for capacity and `l2_regularization` for leaf shrinkage. Histogram trees can learn which branch receives missing values. Pass explicit categorical columns and keep their cardinality within the bin budget. The constraints demo puts the category first, restricts interactions and enforces a nondecreasing effect on one numeric column. A separate run uses early stopping and checks 100 ordered predictions.

## Practice

Reduce max_bins from 64 to 8 in the constraint example. Compare monotonicity with unconstrained predictions. Explain why a nominal category cannot be assigned an increasing slope.

[Module guide](../../README.md) · [Next lesson](../17_Model_Evaluation/README.md)
