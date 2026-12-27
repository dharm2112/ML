# 8 · Advanced Concepts

**Goal** — Read steep areas and nested Xi intervals.

Open the notebook [xi](xi.ipynb).

## A relative threshold

Consider consecutive positive finite reachability heights rᵢ and rᵢ₊₁. A steep drop satisfies rᵢ₊₁ ≤ (1−ξ)rᵢ. A steep rise satisfies rᵢ ≤ (1−ξ)rᵢ₊₁. With ξ=0.2, a fall from 10 to 8 and a rise from 8 to 10 meet the criterion. A fall from 10 to 9 does not.

These inequalities identify candidate edges. The [Xi extractor](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.cluster_optics_xi.html) groups steep areas, checks intervening heights and minimum size, and can correct boundaries using predecessors. A single abrupt drop is insufficient evidence for a cluster. Zero and infinite entries need special handling.

## Read the hierarchy

The [mall fit](../../outputs/mall.json) has six intervals but only three labeled groups. The interval [43,70] contains 28 positions. It nests inside [6,97] and [5,138]. The outer interval [0,199] spans the full ordering. Extract original IDs with model.ordering_[43:71]. Smaller accepted clusters may occupy parts of a larger interval, so counting intervals overstates the number of flat labels.

## Cost and reproducibility

The scratch implementation scans n rows of d features for every processed point. Its distance work is O(n²d). With U successful queue updates, heap work adds O(U log n). Stale entries can accumulate to O(n²) in dense cases. The retained ordering and distance arrays are linear in n. Scikit-learn uses a different, heap-free ordering implementation with quadratic time in n.

Bound max_eps when justified by the task and benchmark search backends. Test sensitivity to row order, especially with tied distances. Undo each permutation before comparing assignments or compare against correspondingly permuted reference labels.

## Practice

For ξ=0.1 does an increase from 9 to 10 qualify as steep? How many rows are in [115,138]?

[Module guide](../../README.md) · [Previous lesson](../07_Evaluation_Metrics/README.md) · [Next lesson](../09_Preprocessing/README.md)
