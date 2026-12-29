# 13 Algorithm Comparison

**Goal** — Choose among five clustering algorithms.

## Which decision does the model support?

| Feature | DBSCAN | OPTICS | HDBSCAN |
|---|---|---|---|
| Density rule | One radius | Density ordering up to max_eps | Hierarchy of mutual reachability cuts |
| Different densities | Limited by shared radius | Xi can extract multiple levels | Branches may survive at different levels |
| Hierarchy | One flat result | Nested intervals with Xi | Condensed tree |
| Noise | −1 | −1 after extraction | −1 outside chosen groups |
| Selection | Density connectivity | Xi steepness or a radius cut | EOM stability or leaves |
| Main choice | eps and neighbor count | Neighborhood and extraction rule | Minimum size and neighbor count |

Use **K-Means** for compact groups where every observation needs a centroid assignment and K is known. Choose **agglomerative clustering** for a merge history under explicit linkage rules. Ward minimizes increases in within-group squared error and normally assigns everyone. DBSCAN works well when one radius has domain meaning. Use OPTICS to inspect valleys before choosing cuts. Use HDBSCAN when a branch selection rule and explicit rejection are useful.

![Five fits on identical inputs](../../outputs/visualizations/comparison.png)

In the [comparison](../../outputs/comparison.csv) K-Means and Ward get the true group count. The three density methods estimate the count. K-Means still scores ARI 0.626 because a wide cloud can attract multiple centers while two tight clouds share one. HDBSCAN reaches 0.969 on this seed. These are illustrative settings, not a benchmark across datasets.

**Exercise.** Increase the spread of the two nearby clouds. Predict which method will merge them first, rerun the script and compare noise as well as ARI.

[Previous lesson](../12_Production_ML/README.md) · [Module guide](../../README.md) · [Next lesson](../14_Interview_Questions/README.md)
