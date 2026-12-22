# 15 · Interview Questions

**Goal** — Practice 50 interview questions.

Cover the answer column. First explain the idea aloud, then reproduce one calculation and one test.

## Concepts and geometry

| Question | Worked answer |
|---|---|
| What is learned? | K prototype vectors and assignments that reduce squared distance. |
| What does unsupervised mean? | No target labels guide fitting. |
| What is K? | The requested number of centers. |
| Must a center be observed? | No. The mean can fall between observations. |
| Can assignments overlap? | Each row gets one hard label, even in a tie. |
| Are IDs ordered? | No. Permuting IDs preserves the partition. |
| What is inertia? | The sum of squared distances to assigned centers. |
| Why square distances? | Squares yield a differentiable mean update and penalize distant rows heavily. |
| Why omit the square root for assignment? | Square root is increasing on nonnegative values. |
| Why can K-Means struggle with crescents? | Nearest-center regions are convex intersections of half-spaces. |
| Is a centroid a medoid? | A medoid is a selected observation. A centroid is an average. |
| Does Euclidean distance measure probability? | No. No probability model is fitted. |

## Optimization and preprocessing

| Question | Worked answer |
|---|---|
| What is Lloyd’s method? | Alternate assignment and mean updates. |
| Does convergence guarantee the global minimum? | No. Different starts can reach different fixed points. |
| What does K-Means++ change? | It spreads initial centers using squared distances. |
| Why use restarts? | They reduce sensitivity to poor seeds. |
| Is a fixed seed evidence of stability? | No. Test multiple seeds and resamples. |
| What causes empty clusters? | Redundant seeds, ties or reassignment can leave a center unused. |
| How can a run stop? | Stable assignments, a small update or an iteration cap. |
| Why does scaling matter? | Multiplying one feature by ten multiplies its squared contribution by 100. |
| Does robust scaling remove outliers? | No. It changes location and scale estimates. |
| Why impute missing entries? | Ordinary dense Euclidean distance needs comparable finite coordinates. |
| Does PCA always improve clustering? | No. It can discard useful separation. |
| How do weights affect a centroid? | They multiply each observation and normalize by total weight. |

## Evaluation and variants

| Question | Worked answer |
|---|---|
| Why can inertia alone favor too many groups? | Additional centers can absorb residual error. |
| What does a negative silhouette mean? | Another group is closer on average than the assigned group. |
| Can silhouette evaluate K=1? | No competing group exists. |
| What is the gap reference? | A simulated null distribution for comparing log dispersion. |
| What does Davies–Bouldin penalize? | High scatter relative to separation. |
| What does Calinski–Harabasz reward? | Large between-group scatter relative to within-group scatter. |
| What is homogeneity? | Each cluster contains members of a single class in the ideal case. |
| What is completeness? | All members of one class stay together in the ideal case. |
| Why ARI instead of label accuracy? | It is invariant to label permutations and adjusts for chance. |
| What does NMI measure? | Normalized shared information between two partitions. |
| Why use mini-batches? | They reduce work per update and allow incremental training. |
| What does Elkan exploit? | Triangle inequality bounds to skip some distance calculations. |

## Mathematical and numerical questions

| Question | Worked answer |
|---|---|
| Derive the center for [1,3]. | Differentiate (1−c)²+(3−c)². The derivative 4c−8 vanishes at 2. |
| Calculate WCSS for [1,3,9,11] at centers 2 and 10. | Four unit squared errors sum to 4. |
| Find the boundary between 2 and 10. | The midpoint 6 has equal distances. |
| Compute silhouette for a=4 and b=2. | (2−4)/4 = −0.5. |
| What is the D² probability for distance 4 against distance 2? | 16/(16+4)=0.8. |
| What is the weighted mean of 1 and 9 with counts 99 and 1? | 108/100 = 1.08. |

## Coding and applied scenarios

| Question | Worked answer |
|---|---|
| Implement assignment in NumPy. | Compute squared distances and call argmin on the center axis. |
| How do you test empty-cluster repair? | Force all assignments to one center and verify a nonempty donor and finite updated means. |
| How do you test an implementation against sklearn? | Share initial centers and compare inertia and permutation-invariant assignments. |
| How would you process ten million rows? | Use partial_fit on representative scaled batches and score in blocks. |
| How do you update a palette image? | Index the rounded center array by pixel labels and restore image dimensions. |
| A new segment has a different ID. What do you compare? | Align centers in original units and inspect membership overlap. |
| All new customers land in one group. What comes first? | Check schema, units and training preprocessing before retraining. |
| A stakeholder wants five marketing groups. What evidence matters? | Check separation, stability, minimum group sizes and measurable differences in response. |

## Practice

Write one full Lloyd iteration using only NumPy and test it on the four addresses.

[Module guide](../../README.md) · [Previous lesson](../14_Comparisons/README.md) · [Interview traps](../../INTERVIEW_TRAPS.md)
