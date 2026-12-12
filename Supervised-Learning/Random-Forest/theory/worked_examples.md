# Random Forest: Worked Mathematics

Run `python examples/bootstrap_and_voting.py` after solving these by hand.

## 1. Bootstrap Inclusion and OOB Probability

For n=5 rows and m=5 draws, a particular row has probability 4/5 of being omitted on one draw. Independent draws give:

$$P(\text{OOB})=(4/5)^5=0.32768.$$

Probability of appearing at least once is **0.67232**. Expected unique count is 5×0.67232=**3.3616**, even though every bootstrap has exactly five draws. Expected appearances of one row is m/n=**1**; that is not a probability of inclusion.

For n=1000, m=1000, OOB probability≈**0.367695**. In general, $(1-1/n)^n\to e^{-1}$. The expected distinct fraction approaches 1−e⁻¹≈**0.632121**. With m=500 draws from n=1000, omission probability≈0.606379: smaller bootstrap samples leave more rows OOB but give each tree less information.

## 2. Construct a Bootstrap by Hand

Population indices are [0,1,2,3,4]. Draw [0,3,3,2,2]. Indices 3 and 2 are duplicated; unique sampled indices are [0,2,3]; OOB indices are [1,4]. Train only on the sampled sequence, including multiplicities. Evaluate rows 1 and 4 with this tree. A second tree gets a new independently drawn sequence.

Without replacement, five draws from five rows always contain all five rows; there are no OOB rows. Do not confuse permutation with bootstrap resampling.

## 3. Hard Versus Soft Classification

Three trees give probability vectors for classes [A,B]:

| Tree | P(A) | P(B) | Hard prediction |
| :--- | :--- | :--- | :--- |
| 1 | 0.51 | 0.49 | A |
| 2 | 0.51 | 0.49 | A |
| 3 | 0.01 | 0.99 | B |

Hard votes: A=2, B=1 → **A**. Soft probabilities: P(A)=1.03/3≈0.343333, P(B)=1.97/3≈0.656667 → **B**. The scratch default and sklearn use the soft result. A hard-vote helper is included explicitly.

For multiclass targets, sum one probability per global class. If a tree only saw A and C during bootstrapping, its [0.4,0.6] must map to [0.4,0,0.6] in global [A,B,C] order. Averaging unaligned arrays is a bug. Equal class scores use a documented deterministic tie rule.

## 4. Regression Aggregation and Split Loss

Tree predictions [10,20,30] give an equal-weight forest mean **20**. Illustrative weights [0.2,0.3,0.5] produce **23**. Those weights are not sklearn's default forest aggregation.

For a squared-error tree with targets [1,2,3,8,9,10], the parent mean is 5.5 and squared deviations sum to 77.5. Parent variance=77.5/6≈12.916667. Splitting into [1,2,3] and [8,9,10] gives means 2 and 9; each child variance is 2/3. Weighted child variance is 2/3, so reduction=**12.25**.

With absolute error, each leaf uses a median. For targets [1,2,100], squared-error prediction=103/3≈34.3333 and absolute-error prediction=**2**. A forest with absolute-error trees still averages their leaf predictions across trees.

## 5. OOB Aggregation for One Row

Suppose row i appears in bootstrap samples for trees 1 and 3, but not 2 and 4. Only trees 2 and 4 may contribute to its OOB prediction. If those trees predict P(class 1)=0.2 and 0.8, its OOB probability is **0.5**, with count **2**. Trees 1/3 are excluded even if they predict perfectly.

For 100 trees and n large with m=n, expected OOB count≈100×0.3679=**36.79**. Under independent bootstrap draws, probability a row has no OOB trees is $(1-P(\text{OOB}))^B$. For B=3, this is approximately 0.6321³≈**0.2526**: roughly a quarter of rows may have no OOB coverage. Do not silently replace missing predictions with class 0 or regression value 0.

The scratch classifier scores only covered rows and reports coverage. Its regressor computes R² on covered rows when that statistic is defined. An OOB score after repeated tuning is not a fresh unbiased final test estimate.

## 6. Variance Reduction and Correlation

Let each tree prediction have variance σ² and every pair covariance ρσ². For their mean:

$$\operatorname{Var}\left(\frac1B\sum_b f_b\right)
=\frac{B\sigma^2+B(B-1)\rho\sigma^2}{B^2}
=\sigma^2\left(\rho+\frac{1-\rho}{B}\right).$$

For σ²=4, ρ=0.2 and B=10, variance=4×(0.2+0.8/10)=**1.12**. At B=100 it is **0.832**. As B→∞ it approaches **0.8**, not zero. If ρ=0, variance becomes σ²/B; if ρ=1, averaging gives no variance reduction. This simplified equal-variance model motivates tree diversity; it is not a universal numerical guarantee for trained forests.

For squared-error regression, expected test error at a fixed input is bias² + model variance + irreducible noise. Bagging mainly addresses variance; it cannot remove irreducible target noise or reliably fix biased shallow trees by merely adding more copies.

## 7. Feature Selection Probability

With d=9 available features and m=3 candidates sampled uniformly without replacement, a specific feature is considered with probability **3/9=1/3**. For two designated features, probability both appear is $m(m-1)/(d(d-1))=6/72=1/12$.

If s features are useful, probability at least one useful feature is offered is:

$$1-\frac{\binom{d-s}{m}}{\binom{d}{m}}.$$

For d=9, s=2, m=3 this equals 1−35/84=**7/12≈0.583333**. Small candidate sets promote diversity but can hide useful predictors. These are candidate probabilities, not probabilities of winning the split.

## 8. SHAP Coalition Arithmetic

For d raw features and coalition S excluding j, the Shapley weight is $|S|!(d-|S|-1)!/d!$. Feature j's contribution is the weighted sum of $v(S\cup\{j\})-v(S)$ over all such coalitions.

Our game value v(S) averages class-1 predictions after keeping query features in S and replacing all other features with rows from the saved training background. Baseline=v(∅); full prediction=v(all). The sum of contributions must equal full prediction−baseline (up to floating error).

For $f(a,b)=0.1+0.2a+0.3b$, query (1,1), background (0,0), baseline=**0.1**, contributions are **0.2** and **0.3**, and total prediction=**0.6**. The tests verify this known result as well as additivity for the fitted forest. Exactness refers to this empirical-background game, not to population causality.

## Practice Questions

1. With n=4,m=4, P(OOB)? **(3/4)⁴=0.31640625**.
2. Tree regression outputs 4,8,12,16? **Mean=10**.
3. d=16 and sqrt candidate count? **4**, so a particular feature is considered with probability **0.25**.
4. σ²=9, ρ=0, B=9? **Ensemble variance=1** under the stated assumptions.
5. A row is in every bootstrap? **No OOB prediction exists for that row**.
6. Do 100 identical trees outperform one by averaging? **Their predictions are unchanged**.
