# 3 · Internal Working

**Goal** — Trace Lloyd’s algorithm and stopping rules.

Open [algorithm workflow](algorithm_workflow.ipynb) · [numerical example](numerical_example.ipynb) in JupyterLab.

The training loop alternates two minimizations. Initialization matters because the objective is nonconvex in labels and centers together.

```mermaid
flowchart TD
  A[Validate and scale training rows] --> B[Choose K and start a run]
  B --> C[Seed K centers]
  C --> D[Assign nearest center]
  D --> E[Repair empty clusters]
  E --> F[Compute means]
  F --> G{Small shift or iteration limit?}
  G -->|No| D
  G -->|Yes| H[Reassign and record inertia]
  H --> I{More starts?}
  I -->|Yes| C
  I -->|No| J[Save preprocessing and lowest-cost centers]
  J --> K[Transform new rows and assign]
```

Random initialization samples rows. With addresses [1,3,9,11] and seeds 1 and 3, the first groups are [1] and [3,9,11]. Updating gives 1 and 7.67. The boundary moves to 4.33, so 3 switches groups. The next centers are 2 and 10.

Each exact assignment and mean update cannot increase WCSS. It is bounded below by zero. With deterministic ties, stable nonempty assignments give a fixed point. This does not prove global optimality. Use independent starts and keep the lowest cost at fixed K.

An empty cluster has no mean. The [NumPy code](../../from-scratch/lloyd.py) moves a distant row from a group with multiple members before averaging. It stops on maximum center shift or max_iter and recomputes nearest labels. At a hard cutoff centers might no longer equal the means of those final labels.

## Practice

What should happen if K exceeds the number of distinct observations?

[Module guide](../../README.md) · [Previous lesson](../02_Mathematics/README.md) · [Next lesson](../04_From_Scratch/README.md)
