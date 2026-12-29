# 11 Visualization

**Goal** — Read four views of the same hierarchy.

![Four views of the same sample](../../outputs/visualizations/trees.png)

Read the [figure code](../../sklearn/library.py) clockwise from the upper left.

1. **Scatter.** Color identifies a group. Larger markers indicate stronger assignments. Gray crosses denote noise when present.
2. **Spanning tree.** Edges connect original coordinates. The edge cost includes neighborhood density, so two similarly long segments can have different weights.
3. **Condensed tree.** Follow increasing lambda downward. Thick branches carry more observations. Circles show selected groups. Width over a range of lambda contributes to stability.
4. **Single linkage.** Read merge heights as mutual reachability costs. A high merge can connect two internally tight groups.

![Two component projection](../../outputs/visualizations/digits.png)

The digits fit used 20 PCA components. Overlap in this view may disappear on another component. A reachability ordering from OPTICS would place observations on a sequence axis. Here the tree records ancestry.

**Exercise.** Identify the last large merge and estimate its reciprocal. Look for a corresponding split in the condensed tree.

[Previous lesson](../10_Real_World_Projects/README.md) · [Module guide](../../README.md) · [Next lesson](../12_Production_ML/README.md)
