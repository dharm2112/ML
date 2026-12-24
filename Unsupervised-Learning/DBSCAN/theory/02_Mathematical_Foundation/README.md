# 2 · Mathematical Foundation

**Goal** — Calculate neighborhoods and reachability.

Open the notebook [neighborhoods](neighborhoods.ipynb).

For d features, Minkowski distance with exponent p≥1 is

$$d_p(x,y)=\left(\sum_{j=1}^{d}|x_j-y_j|^p\right)^{1/p}.$$

At p=1 this is Manhattan distance. At p=2 it is Euclidean distance. Between (0,0) and (3,4), the distances are 7 and 5 respectively. With ε=5 the second point lies exactly on the Euclidean boundary and is included.

$$N_\epsilon(x)=\{y\in D:d(x,y)\leq\epsilon\},\qquad x\text{ is core if }|N_\epsilon(x)|\geq\mathrm{MinPts}.$$

For unweighted observations, the zero distance to oneself supplies one count. With MinPts=3 a core needs at least two other rows.

## Work through every point

| Position | Neighborhood at ε=1 | Count | Role |
|---:|---|---:|---|
| 0 | 0, 1 | 2 | Border |
| 1 | 0, 1, 2 | 3 | Core |
| 2 | 1, 2, 3 | 3 | Core |
| 3 | 2, 3 | 2 | Border |
| 7 | 7, 8 | 2 | Border |
| 8 | 7, 8, 9 | 3 | Core |
| 9 | 8, 9 | 2 | Border |
| 13 | 13 | 1 | Noise |

## Three relationships

- **Directly density-reachable** means y lies within ε of a core x. Thus 0 is directly reachable from 1. The reverse fails because 0 is border.
- **Density-reachable** means a chain of direct steps exists. From 1 take 1 → 2 → 3. The last point may be border. Every point that continues the chain must be core.
- **Density-connected** means a common point can reach both endpoints. Point 1 reaches 0 and 3, so these endpoints are density-connected even though they are three units apart.

A cluster grows from a connected component of core points and includes its neighboring border points. A shared border can have two possible owners. It cannot fuse core components.

## Practice

Explain why 0 and 3 are density-connected even though neither can start an expansion.

[Module guide](../../README.md) · [Previous lesson](../01_Introduction/README.md) · [Next lesson](../03_Internal_Working/README.md)
