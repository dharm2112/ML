# 7 · Optimal K Selection

**Goal** — Choose K using multiple signals.

For fixed preprocessing the optimal inertia cannot rise as K increases because a new center can reproduce or improve an existing partition. At one center per distinct row it can reach zero. An elbow is a slowdown in improvement. Independent local optima can obscure it.

![Inertia, silhouette and gap](../../outputs/visualizations/selection.png)

For point i, aᵢ is its mean distance to other members of its group. For each other group compute the mean distance from i to that group. The smallest of those means is bᵢ. The silhouette is

$$s_i=\frac{b_i-a_i}{\max(a_i,b_i)}.$$

At a=2 and b=5 it equals 0.6. Near zero suggests a boundary. A negative value suggests another group is closer on average. Singletons receive zero in scikit-learn. The statistic needs between 2 and n−1 distinct labels.

## Gap statistic

Generate B uniform reference datasets in the observed feature bounding box and fit each at the same K. Gap(k) is mean log reference WCSS minus observed log WCSS. Use the standard deviation of reference log costs multiplied by √(1+1/B) as sₖ. The one-standard-error rule chooses the first k where Gap(k) ≥ Gap(k+1)−sₖ₊₁.

The [actual scores](../../outputs/mall.json) show inertia 108.92 → 65.57 → 55.06 for K=4,5,6. Silhouette peaks at 0.555 for five. The gap at one is 0.419 versus 0.185 at two, so the first qualifying K is **one**, even though five has a larger gap than one. The reference distribution and only ten draws limit the conclusion.

The [selection code](../../production/segments.py) uses the highest silhouette over K=2…9 for an exploratory segmentation task. Five is a useful candidate. Check stability across resamples, change the reference geometry and validate that distinct actions are worthwhile before using these groups operationally.

## Practice

What can a two-cluster silhouette miss about smaller subgroups?

[Module guide](../../README.md) · [Previous lesson](../06_Hyperparameter_Tuning/README.md) · [Next lesson](../08_Evaluation_Metrics/README.md)
