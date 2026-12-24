# 8 · Advanced Concepts

**Goal** — Diagnose ambiguous borders and scaling limits.

Open the notebook [shared border](shared_border.ipynb).

With ε=1 and MinPts=4, try [−1.8,−1.7,−1.6,−1,0,1,1.6,1.7,1.8]. Point 0 sees only −1, 0 and 1. It is border. Points −1 and 1 are cores supported by their respective sides. They are two units apart and cannot connect through 0.

The [reversal experiment](../../outputs/experiments.json) shows that 0 joins whichever side expands first. Compare who shares a label with 0 after restoring the original order. Comparing the raw cluster numbers would miss the change. The core components remain stable.

## Time and memory

For n rows and d features, one full scan costs O(nd). The NumPy code visits each row once, for O(n²d) distance work and O(nd+n) working storage including data. Trace snapshots can add O(n²). Scikit-learn bulk neighborhood storage can approach O(n²) for a large radius.

KD-trees prune axis-aligned regions. Ball trees use distance bounds around groups of points. With favorable low-dimensional geometry, an indexed search can approach O(n log n) plus the number of returned neighbors across all queries. Dense results or many irrelevant dimensions can erase this advantage. Benchmark against brute force.

For a sparse radius graph retain all edges within the radius, including explicit zero-distance neighbors. The [experiment](../../sklearn/experiments.py) sorts each sparse row by distance and verifies the precomputed result against direct fitting. Build in blocks when the final graph is sparse but the temporary work is large.

When one radius merges dense groups before finding sparse ones, inspect OPTICS reachability or HDBSCAN’s hierarchy of stable groups.

## Practice

Why would adding one more observation near 0 potentially fuse both sides?

[Module guide](../../README.md) · [Previous lesson](../07_Evaluation_Metrics/README.md) · [Next lesson](../09_Preprocessing/README.md)
