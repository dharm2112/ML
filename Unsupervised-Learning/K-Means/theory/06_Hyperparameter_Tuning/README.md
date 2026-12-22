# 6 · Hyperparameter Tuning

**Goal** — Experiment with initialization and convergence.

Run `python sklearn/experiments.py`. The [24-run sweep](../../outputs/experiments.json) holds standardized mall rows and K=5 fixed while varying initialization, starts, limit, tolerance and solver.

| Parameter | Effect | Experiment |
|---|---|---|
| n_clusters | Number of representatives | Compare K=1 through 9 separately |
| init | Starting positions | Compare random with k-means++ or pass a center matrix |
| n_init | Independent starts | Compare 1 and 10, keeping the lowest cost |
| max_iter | Updates per start | Compare 1 and 100 |
| tol | Sensitivity to small changes | Compare 0.0001 and 0.1 |
| random_state | Controls draws | Fix 42 to reproduce, then vary to assess stability |
| algorithm | Assignment strategy | Lloyd scans distances. Elkan uses bounds and extra storage |
| verbose | Progress output | Set 1 to inspect iteration costs |

A random single start stopped after one step gave inertia 108.995. The selected mall run reached 65.568. Compare one parameter at a time before attributing the change. The NumPy tolerance measures absolute maximum shift. Scikit-learn uses a scaled tolerance, so equal numeric settings need not stop together.

## Practice

Why should an explicit starting matrix generally use n_init=1?

[Module guide](../../README.md) · [Previous lesson](../05_Scikit_Learn/README.md) · [Next lesson](../07_Optimal_K_Selection/README.md)
