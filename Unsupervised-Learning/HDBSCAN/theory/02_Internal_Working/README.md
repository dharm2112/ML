# 02 Internal Working

**Goal** — Trace a sparse bridge through the MST and tree.

## From raw points to branches

1. For each point, find the distance to its kth other neighbor. A large core distance signals a sparse neighborhood.
2. Price each pair at the largest of the two core distances and their direct distance. A bridge point with core distance 6 makes even its length-1 edge cost at least 6.
3. Build a **minimum spanning tree** (MST). Prim's algorithm starts at one point and repeatedly takes the cheapest edge from a visited vertex to an unvisited one. With n vertices it needs n−1 edges.
4. Add tree edges in ascending order to record single-linkage merges. At any threshold the MST connects the same components as the full thresholded graph. The path in the MST minimizes the largest edge required to connect its endpoints.
5. Read those merges backwards. Remove expensive edges first. The remaining components satisfy increasingly strict density requirements.

## Condense a split

With minimum size 4, a split of 10 into 3 and 7 sheds three points while the original branch continues with seven. A split into 4 and 6 ends the parent and starts two children. A split of 7 into 3 and 4 continues with four. When neither child qualifies the branch ends.

Excess of Mass (EOM) compares each branch's accumulated stability with the sum from its selected descendants, working upwards. Leaf selection takes terminal branches. Assign points under a selected branch to its label. A point shed earlier can still belong to a selected ancestor. Those without one remain noise.

**Check.** A parent scores 12 and its two best child subtrees score 5 and 8. EOM keeps the children because 13 exceeds 12.

[Open the notebook](edges.ipynb)

[Previous lesson](../01_Introduction/README.md) · [Module guide](../../README.md) · [Next lesson](../03_Mathematics/README.md)
