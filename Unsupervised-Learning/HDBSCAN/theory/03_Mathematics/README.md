# 03 Mathematics

**Goal** — Reproduce all seven labels by hand.

## Distances and density

For points (1,2) and (4,6), Euclidean distance is √(3² + 4²) = 5 and Manhattan distance is |3| + |4| = 7. With core distances 2 and 6, the Euclidean mutual reachability cost at default alpha is 6.

$$d_{mr}(a,b)=\max\{c_k(a),c_k(b),d(a,b)\}$$

A spanning tree minimizes the sum of edge weights subject to connecting every point without cycles. The inverse distance $\lambda=1/d_{mr}$ increases as edges get shorter.

## A complete dry run

Take coordinates **0, 1, 3, 13, 15, 16, 40**. Use one other neighbor, minimum cluster size 3 and exclude the root from selection. The core distances in input order are **1, 1, 2, 2, 1, 1, 24**. With k = 1 no pair is closer than either endpoint's nearest neighbor, so every off-diagonal cost equals the raw distance.

| MST edge | Cost | Ascending merge |
|---|---:|---|
| 0–1 | 1 | First pair |
| 15–16 | 1 | Second pair |
| 1–3 | 2 | Left triple |
| 13–15 | 2 | Right triple |
| 3–13 | 10 | Six together |
| 16–40 | 24 | All seven |

Total cost is 40. Any path from 0 to 40 costs at least 40, so this chain is optimal.

Read upwards in density. At λ = 1/24 the singleton 40 falls away. At 1/10 two qualifying triples are born. At 1/2 each splits into a pair and singleton. Neither fragment qualifies. The cost-1 edges therefore add no further branch lifetime.

$$S(C)=\sum_{p\in C}(\lambda_{exit}(p,C)-\lambda_{birth}(C))$$

The root accumulates 1/24 + 6/10 ≈ 0.642. Each triple accumulates 3 × (0.5 − 0.1) = 1.2. Both methods choose both triples, yielding **0, 0, 0, 1, 1, 1, −1** up to renaming. Raw stability and normalized persistence use different scales.

**Check.** Raise minimum size to 4. Neither triple qualifies. With root selection disabled all points become noise.

[Open the notebook](stability.ipynb)

[Previous lesson](../02_Internal_Working/README.md) · [Module guide](../../README.md) · [Next lesson](../04_From_Scratch/README.md)
