# Decision Trees: Worked Mathematics

Work through these by hand, then run `python examples/manual_calculations.py` from the Decision-Tree directory. Logs in entropy use base 2 (bits); log loss conventionally uses natural logs.

## 1. Entropy, Gini and Classification Error

A node contains 3 class-A and 1 class-B observations, so p(A)=3/4 and p(B)=1/4.

1. Entropy: −0.75 log₂(0.75) − 0.25 log₂(0.25) = 0.311278 + 0.5 = **0.811278 bits**.
2. Gini: 1 − (0.75² + 0.25²) = 1 − 0.625 = **0.375**.
3. Classification error: 1 − max(0.75,0.25) = **0.25**.

A pure node has (1,0): all three measures are zero. A balanced binary node has (0.5,0.5): entropy=1, Gini=0.5, error=0.5. Never evaluate log(0) directly; zero-probability terms contribute zero.

**Why classification error is less sensitive:** split a (0.75,0.25) parent into equally sized children with probabilities (0.6,0.4) and (0.9,0.1). Both still predict A. Weighted classification error=(0.4+0.1)/2=0.25, unchanged. Weighted Gini=(0.48+0.18)/2=0.33, lower than the parent's 0.375. Gini detects increased purity even without an immediate reduction in majority-vote errors.

## 2. Compare Candidate Features Using Information Gain

Eight examples contain four A and four B. The parent entropy is 1.

| Candidate | Left counts (A,B) | Right counts (A,B) | Weighted entropy | Information gain |
| :--- | :--- | :--- | :--- | :--- |
| Feature F at threshold t₁ | (3,1) | (1,3) | (4/8)×0.811278 + (4/8)×0.811278 = 0.811278 | **0.188722** |
| Feature G at threshold t₂ | (4,2) | (0,2) | (6/8)×0.918296 + (2/8)×0 = 0.688722 | **0.311278** |
| Feature H at threshold t₃ | (4,0) | (0,4) | 0 | **1.0** |

If all candidates meet minimum leaf/sample constraints, H wins. If H is unavailable, G wins. Averaging child entropy without size weights would incorrectly give G a weighted entropy of 0.459148 instead of 0.688722.

For a single numeric feature with sorted distinct values [1,2,3,4], candidate midpoints are 1.5, 2.5 and 3.5. If labels are [A,A,B,B], threshold 2.5 produces pure children and is optimal. Query 2.5 takes the left branch; 2.5001 takes the right branch in our float64 scratch model.

## 3. The Same Candidates Using Gini

Parent Gini=0.5. For F, both children have Gini=0.375, so ΔG=0.5−0.375=**0.125**.

For G, left probabilities are (2/3,1/3), Gini=1−4/9−1/9=4/9. Right Gini=0. Weighted child impurity=(6/8)×(4/9)=1/3. Reduction=0.5−1/3=**1/6≈0.166667**.

For H, both children are pure: reduction=**0.5**. Both criteria rank these particular candidates H > G > F, but they need not rank every possible set of candidates identically.

## 4. Regression Split and Leaf Predictions

For targets [1,2,3,8,9,10], parent mean=33/6=5.5. Squared deviations are [20.25,12.25,6.25,6.25,12.25,20.25], totaling 77.5. Parent MSE=77.5/6=**12.916667**.

Split into [1,2,3] and [8,9,10]. The leaf means are **2** and **9**. Each child has squared deviations [1,0,1] and variance 2/3. Weighted child variance=(3/6)×(2/3)+(3/6)×(2/3)=2/3. Variance reduction=12.916667−0.666667=**12.25**.

For MAE, a parent median is 5.5; absolute deviations sum to 21, so parent impurity=3.5. Child medians are 2 and 9, each with mean absolute deviation 2/3. Reduction=3.5−2/3=**2.833333**.

**Derivation:** minimize squared loss $L(a)=\sum_i(y_i-a)^2$. Then $L'(a)=2na-2\sum_i y_i=0$, so a is the mean; $L''(a)=2n>0$ proves a minimum. Absolute loss is piecewise linear with slope “count left minus count right,” so a median minimizes it. For [1,2,100], mean=34.3333 but median=2, showing target-outlier sensitivity.

## 5. Local Gain Versus Global Impurity Decrease

A node contains 20 of the original 100 training rows. A candidate reduces local Gini by 0.10. Its globally weighted decrease is (20/100)×0.10=**0.02**. A `min_impurity_decrease` of 0.03 rejects this split, even though local gain 0.10 exceeds 0.03.

The same factor is used when accumulating impurity-based feature importance. If feature A earns global decreases totaling 0.18 and feature B earns 0.06, normalized importances are **0.75 and 0.25**. These describe the fitted tree's split usage, not causal effects.

## 6. Cost-Complexity Pruning

A four-leaf subtree has total weighted leaf impurity R(T)=0.10. Replacing it with one leaf gives R(t)=0.40. The effective alpha is:

$$\alpha_{eff}=(0.40-0.10)/(4-1)=0.10.$$

At α=0.05, keep-subtree cost=0.10+0.05×4=**0.30**; one-leaf cost=0.40+0.05=**0.45**. Keeping the subtree is better.

At α=0.15, keep-subtree cost=0.10+0.15×4=**0.70**; one-leaf cost=0.40+0.15=**0.55**. Pruning is better. At α=0.10 both costs equal 0.50. In a larger tree the weakest-link algorithm repeatedly prunes the smallest effective-alpha subtrees, accounting for updated structure. Select useful strength using validation, not training cost alone.

## 7. Leaf Probabilities and Log Loss

A leaf with counts [8,2] predicts class 0, with probabilities [0.8,0.2]. A class-1 observation arriving there incurs log loss −ln(0.2)=**1.60944**. A class-0 observation incurs −ln(0.8)=**0.22314**.

With per-class weights [1,4], weighted leaf counts become [8,8], giving probabilities [0.5,0.5]. Training weights also change split choices, so this arithmetic isolates only leaf estimation; it does not describe the entire refitted tree.

## Practice Without Code

1. Find entropy and Gini for counts [2,2,4]. **Answer:** 1.5 bits and 0.625.
2. Can a node with five rows split when `min_samples_leaf=3`? **Answer:** no; two valid children require at least six rows.
3. What does a mean-based regression leaf with targets [3,3,9] predict? **Answer:** 5; a median-based leaf predicts 3.
4. A subtree has three leaves, R(T)=0.08 and R(t)=0.20. Find its effective alpha. **Answer:** (0.20−0.08)/(3−1)=0.06.
5. Can a greedy method guarantee the globally best tree? **Answer:** no; local gain does not search all downstream structures.
