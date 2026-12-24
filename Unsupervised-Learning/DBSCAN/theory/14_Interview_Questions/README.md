# 14 · Interview Questions

**Goal** — Practice 50 interview questions.

Cover the answers, sketch the neighborhoods and check your reasoning with the [NumPy implementation](../../from-scratch/density.py).

## Definitions

| Question | Answer |
|---|---|
| What does DBSCAN stand for? | Density-Based Spatial Clustering of Applications with Noise. |
| Must you set K? | No. The core connectivity structure determines the number of groups. |
| What is ε? | The maximum distance for a single neighborhood step. |
| Does the boundary count? | Yes. The distance test includes equality. |
| What is MinPts? | The minimum local support required for a core. |
| Does the row count itself? | Yes, in the usual unweighted formulation. |
| What is a core? | A row whose closed neighborhood meets the minimum count. |
| What is a border? | A non-core row within reach of a neighboring core. |
| What is noise? | A row that is neither core nor border at the chosen settings. |
| What does −1 mean? | The model left that observation unassigned. |

## Reachability and structure

| Question | Answer |
|---|---|
| What makes a step directly density-reachable? | The origin must be core and the destination within ε. |
| Is direct reachability symmetric? | Between neighboring cores yes. A border cannot expand back. |
| What is density reachability? | A chain of direct steps. |
| What is density connectivity? | A common observation can reach both endpoints. |
| Is density connectivity symmetric? | Yes. The same common origin works in either order. |
| Can a cluster exceed ε in diameter? | Yes. Its core path can contain many steps. |
| Can a border merge two groups? | No. It cannot extend the chain. |
| Can a border touch two groups? | Yes. Whichever group expands first may claim it. |
| Why track visited and assigned separately? | A visited non-core point can gain membership later. |
| Why can DBSCAN follow a curved group? | Connectivity depends on local steps without one global center. |

## Parameters and evaluation

| Question | Answer |
|---|---|
| What happens with MinPts=1? | Every unweighted point is core, so the result is the connected components of the radius graph. |
| What if MinPts exceeds sample size? | All unweighted points are noise. |
| Does a larger radius always reduce cluster count? | New groups can form before existing ones merge. |
| Can reducing ε increase noise? | Yes. Core support and border coverage can shrink. |
| Why scale? | The metric otherwise depends on arbitrary measurement units. |
| What does a k-distance graph show? | Sorted distances required for a particular local count. |
| Does a knee prove the best radius? | No. It suggests a range to investigate. |
| Should noise be treated as one cluster? | Report the convention. Unrelated noise points need not resemble one another. |
| Can silhouette be undefined? | Yes, for example when fewer than two retained groups exist. |
| Why use ARI? | It compares partitions while ignoring arbitrary cluster names and adjusting for chance. |

## Algorithms and engineering

| Question | Answer |
|---|---|
| What is the cost of brute-force queries? | O(n²d) for n rows of dimension d. |
| Why can a large radius exhaust memory? | Stored neighborhoods can contain nearly all pairs. |
| What does a KD-tree prune? | Axis-aligned regions outside the search radius. |
| What does a Ball Tree prune? | Metric balls excluded by distance bounds. |
| Does leaf_size regulate density? | No. It changes tree search costs. |
| Why use a sparse graph? | It can store only local edges when neighborhoods are small. |
| What is OPTICS useful for? | Exploring reachability over different density scales. |
| Why might HDBSCAN help? | It extracts stable groups across a density hierarchy. |
| Why is ordinary predict absent? | New observations can change old core status and connectivity. |
| When is a frozen assignment suitable? | When matching a fixed reference matters more than discovering new groups immediately. |

## Math, code and scenarios

| Question | Answer |
|---|---|
| For displacement (3,4), what are Euclidean and Manhattan distances? | Five and seven. |
| At ε=1 and MinPts=3, classify 1 in [0,1,2]. | All three rows qualify, so it is core. |
| Classify 0 in the same example. | It sees two rows and lies beside a core, so it is border. |
| How do you count clusters in Python? | Use len(set(labels) - {-1}). |
| How do you find border indices? | Exclude core indices and filter out labels equal to −1. |
| How do you test provisional noise? | Visit an edge point before its neighboring core and verify it later receives the group ID. |
| How do you convert 350 meters for haversine? | Use radian coordinates and 0.35 divided by 6371.0088 for the radius. |
| Why is anomaly precision zero in the project? | Every flagged transaction belongs to the ordinary class. |
| How would you detect a new dense region? | Inspect repeated unmatched rows and refit a review window. |
| Why compare multiple seeds for K-Means but multiple orders for DBSCAN? | K-Means starts can differ. DBSCAN traversal can change shared-border ownership. |

## Practice

Implement radius search and a queue-based expansion. Include tests for duplicates, all noise and a shared border.

[Module guide](../../README.md) · [Previous lesson](../13_Comparison/README.md) · [Interview traps](../../INTERVIEW_TRAPS.md)
