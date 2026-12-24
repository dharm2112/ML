# 1 · Introduction

**Goal** — Recognize a cluster without choosing K.

Open the notebook [point types](point_types.ipynb).

Imagine people standing along a road at positions 0, 1, 2, 3, 7, 8, 9 and 13. A group can stretch along the road as long as it has a chain of crowded neighborhoods. The person at 13 stands alone.

**DBSCAN** stands for Density-Based Spatial Clustering of Applications with Noise. You choose a radius ε and a minimum neighborhood count MinPts. The number of groups emerges from those choices. K-Means assigns every observation to one of K centers. DBSCAN can leave observations unassigned and follow curved shapes.

![Core, border and noise](../../outputs/visualizations/roles.png)

Here ε=1 and MinPts=3. Count the point itself. At 1 the neighborhood is {0,1,2}, so 1 is **core**. At 0 only {0,1} are nearby, but 1 is core, so 0 is **border**. At 13 no core is nearby, so 13 is **noise**.

Try density clustering for GPS hotspots, irregular spatial groups and unusual observations. First check that distance has a clear meaning. A single radius may fail across regions with very different densities. A noise label describes this sample and these settings. It does not establish an error or fraud.

## Practice

Classify positions 3 and 8 before reading the next lesson.

[Module guide](../../README.md) · [Next lesson](../02_Mathematical_Foundation/README.md)
