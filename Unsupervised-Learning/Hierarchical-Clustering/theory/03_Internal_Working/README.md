# 3 · Internal Working

**Goal** — Update the matrix after every merge.

Open the notebook [merge trace](merge_trace.ipynb).

Use average linkage for the whole example. Each row starts as one cluster. Pick the smallest off-diagonal distance, record the two IDs and their distance, then replace their rows and columns with distances to the new group.

First merge A and B at height 2. Their average distance to C is (7+5)/2=6. To D it is (10+8)/2=9.

| Group | AB | C | D |
|---|---:|---:|---:|
| AB | 0 | 6 | 9 |
| C | 6 | 0 | 3 |
| D | 9 | 3 | 0 |

C and D now merge at 3. The last distance is (6+9)/2=7.5. Merging the two pairs completes the tree in three steps. In general a complete binary hierarchy on n observations needs n−1 merges. Stop after n−k merges for exactly k groups or retain the full history for later cuts.

```mermaid
flowchart TD
  A[Prepare and scale features] --> B[Compute pair distances]
  B --> C[Find the closest active pair]
  C --> D[Record IDs, height and size]
  D --> E[Update distances using linkage]
  E --> F{One cluster left?}
  F -->|No| C
  F -->|Yes| G[Draw tree and inspect cuts]
  G --> H[Evaluate and profile groups]
```

The [implementation](../../from-scratch/hierarchy.py) breaks ties by node ID. Identical observations may legitimately merge at zero.

## Practice

After merging A and B, why must the distance between C and D stay at 3?

[Module guide](../../README.md) · [Previous lesson](../02_Mathematical_Foundation/README.md) · [Next lesson](../04_Linkage_Methods/README.md)
