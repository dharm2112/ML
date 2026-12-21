# 2 · Mathematical Intuition

**Goal** — Derive gradients, smoothed statistics and leaf values.

Start at a constant F₀ and add Fₜ(x)=Fₜ₋₁(x)+ηfₜ(x). Each tree approximates a useful correction. For ℓ=(y−F)²/2, differentiating gives g=F−y and h=1. The negative gradient is the residual. For binary log loss ℓ=log(1+exp(F))−yF, differentiation gives g=p−y and h=p(1−p), where p is the sigmoid of the raw score.

## Estimate a leaf

For a constant correction w, sum the second-order terms and add an L2 penalty. With G=Σg and H=Σh, the variable part is Gw+(H+λ)w²/2. Set its derivative G+(H+λ)w to zero. The minimizer is −G/(H+λ). For residuals 2 and 4, λ=1 gives w=6/3=2. Rate 0.3 adds 0.6. This single Newton step illustrates the principle. Native leaf estimation can take multiple steps.

## Derive a prefix statistic

Treat a prior mean p as a pseudo-sample of weight a. Earlier matching rows have count n and positive sum s. Pooling them gives (s+ap)/(n+a). For row i in permutation σ,

$$T_i=\frac{a p + \sum_{j<i} [c_{\sigma_j}=c_{\sigma_i}]y_{\sigma_j}}{a+\sum_{j<i}[c_{\sigma_j}=c_{\sigma_i}]}.$$

For cities A,B,A,A and labels 1,0,0,1, use p=0.5 and a=1. The third row sees one previous A with label 1, giving 1.5/2=0.75. The fourth sees two with sum 1, giving 1.5/3=0.5. A future A uses the training totals 2.5/4=0.625. CatBoost's CTR family also includes bucketed targets and counts. This binary statistic is one teaching example.

## Check the calculation

```python
print((1+.5)/(1+1), (1+.5)/(2+1), (2+.5)/(3+1))
print(.3*(2+4)/(2+1))
```

0.75, 0.5 and 0.625 are three different histories. The regression score changes by 0.6.

[Explore the implementation](../../from-scratch/ordered.py)

## Practice

Why would estimating the prior from every target reintroduce some label dependence?

[Module guide](../../README.md) · [Previous lesson](../01_Introduction/README.md) · [Next lesson](../03_Internal_Working/README.md)
