# 01 Introduction

**Goal** — Decide when one density threshold is too restrictive.

Imagine two busy streets and one spread-out market. A small radius connects the shoppers on each street but fragments the market. Increase it and a few crossing points may connect both streets. DBSCAN asks you to choose one radius for all three places.

**HDBSCAN** stands for Hierarchical Density-Based Spatial Clustering of Applications with Noise. It tracks which groups survive as density requirements change. A loose market can survive over one range and a busy street over another. An observation outside every selected group receives label `-1`.

| If you need… | Try | What you inspect |
|---|---|---|
| A known, meaningful radius | DBSCAN | Connected regions at that radius |
| A view across radii | OPTICS | Valleys in reachability order |
| A flat grouping across levels | HDBSCAN | Stable branches or leaves |

Use it to explore local hotspots, customer behavior or unusual events. If distances carry little meaning or groups overlap smoothly, a hierarchy can still be misleading.

**Try it.** In the notebook, watch what happens to the group count when noise falls. Explain how two true groups could become one.

[Open the notebook](density.ipynb)

[Module guide](../../README.md) · [Next lesson](../02_Internal_Working/README.md)
