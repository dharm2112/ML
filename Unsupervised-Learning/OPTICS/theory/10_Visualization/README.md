# 10 · Visualization

**Goal** — Interpret the reachability plot from left to right.

Open the notebook [valleys](valleys.ipynb).

![Ordering and reachability](../../outputs/visualizations/ordering.png)

1. Find the processing position on the horizontal axis. It is neither time nor original row number.
2. Read the incoming reachability height. A sustained low run indicates a dense region at this scale.
3. Compare with core distance to see whether a point can also support the next expansion locally.
4. Look for sustained valleys bounded by rises. A high entry can mark a transition or a new root. Never interpret infinity as a measured anomaly score.

![Xi extractions from a common ordering](../../outputs/visualizations/xi.png)

These panels reuse one customer ordering. The heights stay fixed. Colors show the extracted labels and gray marks noise. Compare which portions lose color as Xi increases. The [nested intervals](../../outputs/visualizations/mall.png) explain why several candidate valleys may contribute only a few flat groups.

![Core distance as the third coordinate](../../outputs/visualizations/surface.png)

The vertical axis adds local core distance to the original two coordinates. Tall points need a wider neighborhood to collect eight observations. This is a visualization of a two-dimensional fit.

## Practice

Pick a high finite peak. How would you recover the original features and predecessor of that row?

[Module guide](../../README.md) · [Previous lesson](../09_Preprocessing/README.md) · [Next lesson](../11_Projects/README.md)
