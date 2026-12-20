# 8 · Histogram Algorithm

**Goal** — Build and subtract histograms.

Bin x=[1,2,3,4] into two groups. Each bin stores gradient sum, curvature sum and count. The entries are (6,2,2) and (−6,2,2). Prefix sums give the left statistics at each boundary. Subtract from the node totals for the right.

![Gradient aggregation](../../outputs/visualizations/bins.png)

Exact search can consider three cuts here. Two bins retain only the middle cut. Histogram construction scans rows, then scoring scans bins. When growing children, scan the smaller child and subtract its entire histogram from the parent to obtain its sibling.

## Check the calculation

```python
print([a-b for a,b in zip([6,-6], [6,0])])
```

[0, −6], the right child’s per-bin gradients.

[Explore the implementation](../../examples/internals.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Give labels for which the best cut would disappear with these bins.

[Module guide](../../README.md) · [Previous lesson](../07_Leaf_Weight_And_Split_Gain/README.md) · [Next lesson](../09_GOSS/README.md)
