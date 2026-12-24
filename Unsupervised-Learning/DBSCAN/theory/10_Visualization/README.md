# 10 · Visualization

**Goal** — Read the expansion and sensitivity charts.

![Ten assignment steps](../../outputs/visualizations/expansion.gif)

The circle follows the inspected row. Gray means unassigned. A cross shows current noise. Colored squares are border members and filled circles are cores. Watch point 0 change from noise to border without expanding.

![Three radius settings on the same customers](../../outputs/visualizations/mall.png)

Read the axes in the original units. The radius applies in standardized coordinates. Triangles indicate borders. Crosses indicate noise. Compare the 0.35 and 0.45 panels and find the bridge that connects several groups. Color IDs can change between runs.

![Three-dimensional fit and PCA view](../../outputs/visualizations/projection.png)

A third coordinate was constructed from the first two to make the geometry easy to inspect. The right side projects the same fitted labels into two dimensions. No second fit occurs. For a general dataset, projected distances can change.

Use [the k-distance and noise curves](../../outputs/visualizations/selection.png) to inspect sensitivity. Run `python examples/plots.py` to recreate all four figures and the animation.

## Practice

Which chart would you use to check whether a proposed radius leaves too many observations unassigned?

[Module guide](../../README.md) · [Previous lesson](../09_Preprocessing/README.md) · [Next lesson](../11_Projects/README.md)
