# 1 · Introduction

**Goal** — Recognize structure at different densities.

Open the notebook [first order](first_order.ipynb).

Imagine two busy bus stops close together and a third stop serving a scattered neighborhood. Draw a small circle around each observation. The first two stops form dense groups, while many people near the third stop have too few neighbors. Widen the circles and the first two groups may join.

**OPTICS** stands for Ordering Points To Identify the Clustering Structure. It explores which observations are easiest to reach from the region already visited. It records the order and the distance needed to bring each row into the exploration. A plot of those distances can reveal crowded and sparse regions at different scales.

DBSCAN uses a single radius to obtain one partition. OPTICS lets you inspect several cuts of one ordering or search for changes in density. You still choose a neighborhood count, a search limit and an extraction rule.

![Three simulated GPS groups under two approaches](../../outputs/visualizations/gps.png)

Try it for location hotspots, customer behavior or unusual observations. Its strengths are irregular shapes, optional noise labels and reusable exploration. Its costs include expensive fitting, sensitivity to feature units and a lack of native prediction for future rows. A global radius can still be preferable when it has a clear operational meaning.

## Practice

If a 150-meter radius is too small for the scattered group, what could go wrong at 600 meters?

[Module guide](../../README.md) · [Next lesson](../02_Mathematical_Foundation/README.md)
