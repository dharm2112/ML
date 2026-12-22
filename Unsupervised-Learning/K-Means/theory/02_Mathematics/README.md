# 2 · Mathematics

**Goal** — Derive the objective and centroid update.

Open [distance metrics](distance_metrics.ipynb) · [centroid calculation](centroid_calculation.ipynb) · [objective function](objective_function.ipynb) in JupyterLab.

Let xᵢ be a d-dimensional point, zᵢ its assigned index and μₖ a center. The within-cluster sum of squares (WCSS), also called inertia, adds one squared distance per point.

$$J=\sum_{i=1}^n\|x_i-\mu_{z_i}\|_2^2=\sum_{k=1}^K\sum_{i:z_i=k}\sum_{j=1}^d(x_{ij}-\mu_{kj})^2.$$

## Fix centers and assign

Each term depends on only one label. Choose zᵢ = argminₖ ‖xᵢ−μₖ‖². The square root is increasing, so ordinary Euclidean distance yields the same nearest center. For displacement (3,4), squared distance is 25 and Euclidean distance is 5. Manhattan distance is 7. Minkowski distance (Σ|Δⱼ|ᵖ)^(1/p) gives Manhattan at p=1 and Euclidean at p=2.

## Fix labels and update

For Nₖ positive, differentiate the cluster cost with respect to μₖ. Setting 2Nₖμₖ−2Σxᵢ=0 yields

$$\mu_k=\frac{1}{N_k}\sum_{i:z_i=k} x_i.$$

The second derivative matrix is 2NₖI, positive definite. Equivalently, moving from the mean to c adds Nₖ‖c−μₖ‖² because centered deviations sum to zero. For absolute coordinate differences a median minimizes the cost. Swapping in Manhattan distance while keeping the mean breaks this derivation.

## A complete iteration

| x | Distance² to 1 | Distance² to 9 | Assigned center |
|---|---:|---:|---:|
| 1 | 0 | 64 | 1 |
| 3 | 4 | 36 | 1 |
| 9 | 64 | 0 | 9 |
| 11 | 100 | 4 | 9 |

Initial inertia is 8. Means become 2 and 10. Each row now contributes 1, giving inertia 4. The next assignments are unchanged. With one center at 6 the cost would be 68.

## Practice

Show that moving the first center from 2 to 3 raises the fixed-label objective by 2.

[Module guide](../../README.md) · [Previous lesson](../01_Introduction/README.md) · [Next lesson](../03_Internal_Working/README.md)
