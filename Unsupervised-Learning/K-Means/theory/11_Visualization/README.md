# 11 · Visualization

**Goal** — Read boundaries, silhouettes and projections.

Run `python examples/plots.py` after training. The [plot script](../../examples/plots.py) renders regions by predicting over a grid in standardized feature space.

![Mall regions, silhouettes and sizes](../../outputs/visualizations/mall.png)

For two centers a and b, expand ‖x−a‖²=‖x−b‖². The xᵀx terms cancel, leaving 2(b−a)ᵀx=‖b‖²−‖a‖². Thus each boundary lies on a perpendicular bisector. A region contains points closer to one center than to any other. A far-away point still gets a label.

Black crosses mark centers. A wide silhouette band indicates many members. The dashed line is the overall mean. Inspect negative values and narrow gaps before naming segments.

![Iris projection](../../outputs/visualizations/pca.png)

The Iris groups are fitted in four standardized dimensions. Both data and centers use the same two-component PCA projection. Points may overlap on the chart while being separated in the original space. Fitting directly on the projection is a different experiment.

## Practice

Can a point appear closer to a different center after PCA? Explain using a discarded coordinate.

[Module guide](../../README.md) · [Previous lesson](../10_Advanced_Concepts/README.md) · [Next lesson](../12_Projects/README.md)
