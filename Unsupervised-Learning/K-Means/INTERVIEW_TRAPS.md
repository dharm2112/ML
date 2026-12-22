# K-Means interview traps

## 1. Should I choose the K with the smallest inertia?

The best achievable cost decreases or stays flat as more centers are allowed. A center per distinct row gives zero. Inspect the elbow, separation, stability and whether groups support useful decisions.

**Follow-up** — The [mall experiment](theory/07_Optimal_K_Selection/README.md) shows why gap and silhouette can disagree.

## 2. Can I use Manhattan distance with the same update?

For absolute coordinate errors, a coordinate-wise median minimizes the cost. For [0,2,10] the median 2 gives absolute cost 10. The mean 4 gives 12.

**Follow-up** — K-Medoids additionally restricts representatives to observed examples.

## 3. Does K-Means++ guarantee the best solution?

It spreads initial centers probabilistically. Different starts can still lead to different local solutions. Fix a seed for reproduction and vary it to assess stability.

**Follow-up** — Compare partitions with adjusted Rand index so swapped IDs do not count as disagreement.

## 4. Do labels and centers always agree after max_iter?

The final labels can be reassigned to the nearest current centers without recomputing means. An early stop can leave centers different from the means of those labels.

**Follow-up** — Check both predict(X) and per-group means rather than relying on one assertion.

## 5. Is a prediction evidence that the new customer fits?

Every finite row gets a nearest center. Even a distant outlier receives a cluster ID. Monitor distances alongside group proportions.

**Follow-up** — A change in proportions alone could also signal a seasonal mix change. Review feature units and data quality first.

[50 interview questions](theory/15_Interview_Questions/README.md) · [Module guide](README.md)
