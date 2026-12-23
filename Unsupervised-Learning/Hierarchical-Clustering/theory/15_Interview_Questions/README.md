# 15 · Interview Questions

**Goal** — Practice 40 interview questions.

Cover the answers. Sketch a four-leaf tree, explain one merge aloud and check your arithmetic against [the NumPy code](../../from-scratch/hierarchy.py).

## Concepts

| Question | Answer |
|---|---|
| What is a hierarchy? | Nested groups that represent several levels of detail. |
| How does agglomeration begin? | Each row starts as its own group. |
| How does divisive clustering begin? | Start with all observations together and split recursively. |
| Must K be specified before fitting? | A full tree can be built first. A flat partition still needs a cut rule. |
| What does a leaf represent? | One observation in an untruncated tree. |
| What does an internal node represent? | The union of its child groups. |
| Can an early merge be undone during standard agglomeration? | No. Later operations only combine existing groups. |
| Can two different label arrays describe the same partition? | Yes. Compare pair membership or ARI. |

## Linkage

| Question | Answer |
|---|---|
| How does single linkage measure separation? | Use the nearest cross-pair. |
| What is chaining? | Short local links connect distant endpoints through intermediate points. |
| What does complete linkage measure? | Use the farthest cross-pair. |
| What is average linkage? | Average all cross-group pair distances. |
| How does centroid linkage differ? | Compare group means directly. |
| What is a centroid inversion? | A later merge has a smaller height than an earlier merge. |
| What does Ward minimize at each step? | The increase in total within-group squared error. |
| Why avoid Manhattan Ward? | The mean and sum-of-squares identity assumes Euclidean geometry. |

## Mathematics

| Question | Answer |
|---|---|
| How many merges for 10 observations? | Nine for the full tree. |
| How many distinct pair distances for 10 observations? | 10×9/2 = 45. |
| How many merges leave four groups from ten? | Six. |
| What are Manhattan and Euclidean distances for displacement (3,4)? | Seven and five. |
| Find single and complete heights across distances 7,10,5,8. | Five and ten. |
| Find the average of those distances. | Thirty divided by four gives 7.5. |
| Recover the Ward cost from height 6. | 6²/2 = 18 under the SciPy convention. |
| If a=2 and b=5, what is silhouette? | (5−2)/5 = 0.6. |

## Dendrograms and evaluation

| Question | Answer |
|---|---|
| Does horizontal leaf spacing indicate distance? | No. Read the vertical height of the common merge. |
| How do you count clusters on a monotone tree? | Count branches crossing a line between merge levels. |
| Can a threshold skip a desired count? | Yes. Tied heights may merge several pairs at once. |
| Does a large height jump prove the best cut? | No. An outlier could create that jump. |
| What is cophenetic distance? | Height where two observations first belong to one node. |
| Is cophenetic correlation a score for a particular cut? | It compares tree heights with pair distances across the whole tree. |
| Which direction is better for Davies–Bouldin? | Lower scatter relative to separation is better. |
| When can ARI and NMI be used? | Compare two partitions of the same observations, including a reference labeling. |

## Coding and scenarios

| Question | Answer |
|---|---|
| How do you avoid merging a row with itself? | Search only unique off-diagonal pairs. |
| How do you update average linkage? | Weight the old distances by their cluster sizes before dividing by the combined size. |
| What is the new ID after merge i? | For zero-based indexing it is n+i. |
| How do you supply SciPy with precomputed distances? | Condense a valid symmetric zero-diagonal matrix using squareform. |
| How can you serve new rows? | Define and validate a separate rule such as nearest saved centroid and disclose its disagreement rate. |
| How should you test stability? | Refit on subsamples and compare shared observations with ARI. |
| Why might a dense text distance matrix fail? | Pairwise storage grows quadratically, even when the feature matrix is sparse. |
| What would you try for curved groups with noise? | Compare density methods such as DBSCAN and inspect sensitivity to the radius. |

## Practice

Implement a function that returns the group count for any cut height and describe how it handles ties.

[Module guide](../../README.md) · [Previous lesson](../14_Comparison/README.md) · [Interview traps](../../INTERVIEW_TRAPS.md)
