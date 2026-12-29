# 14 Interview Questions

Try answering aloud, then check the second column. Finish with the [interview traps](../../INTERVIEW_TRAPS.md).

## Intuition

| Question | Short answer |
|---|---|
| 1. Explain HDBSCAN simply? | It tracks groups across density levels and selects persistent branches. |
| 2. Why can one radius fail? | It can merge two dense groups before connecting a looser one. |
| 3. When prefer DBSCAN? | A known distance threshold defines meaningful adjacency. |
| 4. When prefer OPTICS? | You want to inspect reachability valleys or try several cuts. |
| 5. Does HDBSCAN require K? | No. The hierarchy and selection settings determine the count. |
| 6. Does it require labels? | No. Labels can support external evaluation. |
| 7. Can it find curved groups? | Yes, when short density-supported links trace the curves. |
| 8. Can everything be noise? | Yes. No qualifying group may survive selection. |
| 9. What does label zero mean? | An arbitrary group ID. |
| 10. Can it separate overlapping populations? | Without a density gap it may merge them. |

## Graph and distances

| Question | Short answer |
|---|---|
| 11. What is core distance? | The distance required to reach a chosen neighbor rank. |
| 12. What is mutual reachability? | At alpha one, the maximum of the two core distances and direct distance. |
| 13. Core costs 3 and 8, direct distance 2? | Mutual reachability is 8. |
| 14. Why penalize sparse bridges? | A few isolated observations can join separate groups under single linkage. |
| 15. Why an MST? | It preserves connectivity across thresholds using n−1 edges. |
| 16. Is the MST unique? | Tied edges can produce several optimal trees. |
| 17. How does Prim grow the tree? | It adds a cheapest edge from the visited set to an outside vertex. |
| 18. What does single linkage measure? | The cheapest edge between two components. |
| 19. What is lambda at distance 4? | One quarter. |
| 20. What happens at zero distance? | Inverse distance can be infinite. The teaching code rejects duplicates. |

## Hierarchy and selection

| Question | Short answer |
|---|---|
| 21. What is condensation? | It prunes undersized branches while preserving point exits and qualifying splits. |
| 22. When are children born? | Both parts of a split reach the size threshold. |
| 23. When does a parent continue? | Exactly one side qualifies. |
| 24. How is stability computed? | Sum each point’s lifetime inside the branch. |
| 25. Five points live from 0.2 to 0.6. Stability? | Five times 0.4 gives 2. |
| 26. What is EOM? | A bottom-up choice between a parent and the best disjoint selection below it. |
| 27. What does leaf select? | Terminal qualifying branches of the condensed tree. |
| 28. Can EOM keep both parent and child? | No. Selected branches represent disjoint groups. |
| 29. How does a point become noise? | Its path has no selected branch. |
| 30. Can a short wide branch win? | Yes. Many short contributions may exceed a few long ones. |

## Tuning and geometry

| Question | Short answer |
|---|---|
| 31. How do size and sample parameters differ? | One prunes by population. The other sets the density neighborhood. |
| 32. Why set min_samples explicitly? | Its default follows minimum cluster size and couples experiments. |
| 33. What does larger k do? | Core distances cannot shrink. Cluster counts can move either way. |
| 34. How can epsilon help? | It suppresses splits below a chosen distance scale. |
| 35. What is alpha for? | It scales direct distance in robust single linkage. |
| 36. When allow a single cluster? | One broad population with noise is plausible. |
| 37. Why scale inputs? | Feature units determine which neighbors look close. |
| 38. Why radians for GPS? | The haversine implementation expects angular coordinates in radians. |
| 39. Why can high dimensions hurt? | Distances can concentrate and obscure local density differences. |
| 40. Can PCA hurt? | Yes. A low-variance direction may distinguish two groups. |

## Evaluation and deployment

| Question | Short answer |
|---|---|
| 41. What does probabilities_ measure? | Strength in the assigned group. |
| 42. What is a soft vector? | Per-group weights that can leave mass unassigned. |
| 43. What is persistence? | A normalized measure of how strongly a cluster survives across levels. |
| 44. Does GLOSH detect fraud? | It ranks local unusualness. Fraud requires separate evidence. |
| 45. How should silhouette handle noise? | Report coverage, exclude noise and ensure at least two valid groups remain. |
| 46. Why ARI over direct accuracy? | Renaming groups preserves pair agreement. |
| 47. Can new points be scored? | Cache prediction data and use approximate_predict with fitted preprocessing. |
| 48. Can such queries discover groups? | No. Discovery requires a new fit. |
| 49. Why monitor group shares? | Stable noise rates can hide shifts between groups. |
| 50. What limits the teaching implementation? | Quadratic storage, distinct inputs and simplified extraction settings. |

[Previous lesson](../13_Algorithm_Comparison/README.md) · [Module guide](../../README.md)
