# 14 · Interview Questions

**Goal** — Practice 50 interview questions.

Cover the answer column. Work through a numerical question by hand and check one coding answer in [the tests](../../production/tests/test_ordering.py).

## Core concepts

| Question | Answer |
|---|---|
| What does OPTICS stand for? | Ordering Points To Identify the Clustering Structure. |
| What is the main output before extraction? | An observation ordering with core distances, reachability values and predecessors. |
| Does the method require K? | No. Group count follows from extraction. |
| Is it parameter free? | No. Support, geometry, search cap and extraction settings matter. |
| What does a low valley indicate? | A sequence of observations reachable at a small scale. |
| What is a root? | An observation starting a new expansion with no incoming offer. |
| Can a root be core? | Yes. Its own neighborhood may be dense. |
| Does a peak always indicate an anomaly? | No. It can mark entry into a new region. |
| Why might a global DBSCAN radius fail? | A radius that covers a sparse group can join dense neighbors. |
| What is a flat partition? | A single label per row after extracting groups from the ordering. |

## Mathematics and ordering

| Question | Answer |
|---|---|
| Does min_samples include self? | Yes when fitting these unweighted data. |
| What is the core distance when the cap excludes too many neighbors? | Infinity. |
| Which core distance enters a proposal? | The processed source’s core distance. |
| Why use the maximum? | Both local support and pair distance must be satisfied. |
| Why keep the minimum proposal? | It is the tightest connection discovered so far. |
| Is reachability symmetric? | No. Different source cores can imply different costs. |
| When does a predecessor change? | When a strictly better offer reaches an unprocessed row. |
| What is the array index of a missing predecessor? | The stored sentinel is −1. Check it before indexing. |
| What happens to duplicate rows? | Enough duplicates can give zero core distance. |
| Can row permutations affect the result? | Roots and equal-cost choices can change the ordering and extracted groups. |

## Extraction and engineering

| Question | Answer |
|---|---|
| What is max_eps? | An upper bound on the neighborhood search. |
| What is eps? | The radius used in DBSCAN-style extraction. |
| Can you recover a larger radius than the graph cap? | No. Refit with the necessary search range. |
| What is xi? | A relative steepness requirement for candidate transitions. |
| Why set min_cluster_size? | To restrict the size of accepted Xi intervals. |
| Why are there more intervals than labels? | Nested candidates can contain smaller selected groups. |
| What is a stale queue entry? | An old offer superseded by a smaller value or an already processed row. |
| What is the scan cost in the teaching implementation? | O(n²d) plus priority queue work. |
| Why benchmark brute force? | High dimensions can weaken tree pruning. |
| Can two requests share the same numeric label with different meanings? | Yes. Refits can renumber or restructure the groups. |

## Worked numerical questions

| Question | Answer |
|---|---|
| Find core distance for sorted distances [0,1,3,9] with m=3 and cap 5. | The third value is 3. |
| What if the cap becomes 2? | Only two rows qualify, so the core distance is infinite. |
| Source core 4 and distance 2. What is the offer? | max(4,2)=4. |
| Current offer 7, source core 2 and distance 3. What changes? | Update to 3 and store that source. |
| Does a fall from 10 to 8 meet Xi 0.2? | Yes, it meets the threshold exactly. |
| How many rows are in interval [43,70]? | 70−43+1=28. |
| What is coverage for 113 noise rows among 200? | 87/200=43.5%. |
| What is silhouette at a=2 and b=5? | (5−2)/5=0.6. |

## Coding and scenarios

| Question | Answer |
|---|---|
| How do you draw the reachability curve? | Plot reachability_[ordering_] against processing position. |
| How do you recover interval members? | Slice ordering_[start:end+1]. |
| How do you compare two shuffles? | Match original row IDs and compare partitions with ARI. |
| How do you test a queue update? | Create a better second offer and verify the final predecessor and absence of duplicate processing. |
| How do you choose GPS units? | Convert coordinates to radians and divide distance by Earth radius in matching units. |
| How should you rank unusually high reachability? | Separate expansion roots and investigate finite values using context. |
| What if all rows are noise? | Report zero coverage and leave internal cluster scores undefined. |
| How do you reuse a fitted ordering? | Call cluster_optics_xi or cluster_optics_dbscan on the saved arrays. |
| How do you test batch isolation? | Score a changed batch and check that the stored model and reference labels stay unchanged. |
| What if a customer requires stable IDs? | Version the partition and use an explicitly validated matching or assignment policy. |
| Why check memory alongside time? | Dense neighborhoods or queued offers can exhaust memory before a run finishes. |
| Why compare coverage with ARI? | Treating all rejected rows as one category can reward rejecting an entire class. |

## Practice

Write a fixed-radius extractor from the ordered arrays. Explain how you handle the first infinite value.

[Module guide](../../README.md) · [Previous lesson](../13_Comparison/README.md) · [Interview traps](../../INTERVIEW_TRAPS.md)
