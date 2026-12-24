# 3 · Internal Working

**Goal** — Trace the expansion queue.

Open the notebook [expansion](expansion.ipynb).

Start with all rows unvisited and unassigned. A visit answers whether the current row can expand. A label answers which group currently owns it. Keep these states separate.

```text
for each unvisited row p
    visit p and collect its closed neighborhood
    if p is not core
        mark p as tentative noise and continue
    start a new cluster and queue its neighbors
    while the queue has entries
        remove q and skip it if already assigned to a cluster
        if q is unvisited
            visit q and collect its neighborhood
            if q is core, enqueue neighbors not yet queued
        assign q to this cluster, including tentative noise
```

![Every assignment in the eight-point example](../../outputs/visualizations/expansion.gif)

At step 1, point 0 has two neighbors counting itself, so it receives −1. At step 2, point 1 starts cluster 0. Its queue contains 0, 1 and 2. At step 3, point 0 changes to border without another search. Point 2 expands to include 3. The same pattern repeats for 7, 8 and 9. Only 13 retains −1.

A row already assigned to a cluster stays there. This gives the first expanding cluster ownership of shared borders. The outer loop ends after every point is visited.

## Practice

What goes wrong if the expansion loop skips every visited point, including tentative noise?

[Module guide](../../README.md) · [Previous lesson](../02_Mathematical_Foundation/README.md) · [Next lesson](../04_From_Scratch/README.md)
