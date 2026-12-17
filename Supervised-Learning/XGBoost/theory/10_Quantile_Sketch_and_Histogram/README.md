# 10 · Weighted quantiles and histograms

The 50th percentile is a median. A weighted quantile finds the first sorted value reaching a requested fraction of cumulative mass. For [1,2,9] weighted [1,1,6], half the mass is 4. The cumulative totals [1,2,8] put the weighted median at 9, while the ordinary median is 2.

[The teaching code](../../examples/splits.py) sorts everything and computes exact weighted ranks. The [research paper](https://arxiv.org/abs/1603.02754) describes merging and pruning bounded summaries for approximate ranks on larger data. In approx, Hessians can influence candidate locations as gradients change. Hist can reuse cuts based on initial data weights. Both accumulate updated gradient and Hessian sums.

![Weighted cut positions](../../outputs/visualizations/bins.png)

## Subtract a histogram

Imagine three bins containing gradients [3,−1,−2] and curvature [2,1,2]. If a child has gradients [2,0,−1] and curvature [1,0,1], its sibling has [1,−1,−1] and [1,1,1]. Compute one histogram and subtract it from the parent. This avoids visiting every sibling row.

For the parent, a cut after bin one yields (3,2) and (−3,3). With λ=1, gain is 9/6 + 9/8 = 2.625. More bins increase candidate resolution and histogram memory.

## Practice

For the same parent, calculate gain after the second bin. Compare with 2.625 and describe what information is lost when bins merge.

[Course guide](../../README.md) · [Next lesson](../11_XGBoost_Regression/README.md)
