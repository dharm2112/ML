# 2 · Ensemble Learning

**Goal** — Compare diversity, bias and variance.

Combining similar trees gives a homogeneous ensemble. Stacking a tree and a linear model under a learned combiner is heterogeneous. Bagged trees can train in parallel. A boosting round needs the previous round’s predictions.

For three independent binary voters with error 0.3, majority error is 3 × 0.3² × 0.7 + 0.3³ = 0.216. Perfectly correlated mistakes leave the error at 0.3. Independence is a teaching assumption here.

Averaging unstable deep trees can reduce variance. Adding simple rules can reduce bias by building a richer function, though fitting noisy labels can raise variance. In the [benchmark](../../examples/benchmark.py), compare the forest and AdaBoost on identical rows.

## Practice

Compute majority error with individual error 0.4. Why does this calculation fail for three identical stumps?

[Module guide](../../README.md) · [Previous lesson](../01_Introduction/README.md) · [Next lesson](../03_Decision_Stumps/README.md)
