# 06 Hyperparameter Tuning

**Goal** — Tune size and density separately.

Start with the smallest group that would lead to action. Hold min_samples fixed while varying min_cluster_size. Its default follows min_cluster_size, so leaving it unset changes two things at once.

| Setting | Experiment and interpretation |
|---|---|
| min_cluster_size | Compare 10, 50 and 150. Four disjoint groups of 150 cannot fit into 500 points. |
| min_samples | Compare 5 and 20. More neighbors generally make sparse regions harder to retain. |
| metric | Replace Euclidean with Manhattan and recompute neighbors. |
| cluster_selection_method | EOM can select broad parents. Leaf favors finer partitions. |
| cluster_selection_epsilon | Suppress fine splits below a distance threshold. Revisit this value after scaling. |
| alpha | Robust single linkage scales the raw distance term by 1/alpha. Keep 1 while tuning simpler controls. |
| allow_single_cluster | Let the root compete when one background population is plausible. |
| prediction_data | Cache structures for later queries and soft memberships at extra memory cost. |

In the [24 configurations](../../outputs/tuning.csv) with size 10, k = 5 and Euclidean distance, leaf splits four source populations into eight groups with 46.4% noise. EOM finds four with 2% noise. Raising k to 20 under EOM leaves 9.2% unassigned.

**Practice.** Filter for at most 10% noise, then inspect group sizes and rerun on subsamples. Excess fragmentation suggests over-clustering. Large branches that hide distinct profiles suggest under-clustering.

[Open the notebook](selection.ipynb)

[Previous lesson](../05_Library_Implementation/README.md) · [Module guide](../../README.md) · [Next lesson](../07_Evaluation_Metrics/README.md)
