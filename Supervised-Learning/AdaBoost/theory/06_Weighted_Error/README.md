# 6 · Weighted Error

**Goal** — Measure mistakes under a distribution.

Define an indicator I that equals 1 for a mistake and 0 otherwise. Its expectation under the current weights is ε = Σᵢ wᵢ I(yᵢ ≠ hᵢ). Divide by Σw if the input weights are unnormalized.

With weights [1,1,1,4,1], missing row 4 costs 4/8. Missing rows 1 and 2 costs 2/8. The second rule makes more mistakes yet has lower weighted error.

A perfect rule gives ε = 0, requiring special handling before taking logs. At 0.5 the vote vanishes. Above 0.5 a binary rule can be inverted to obtain error 1−ε. Our search evaluates both orientations.

## Practice

Evaluate a rule that misses rows 3 and 4. What would its opposite cost?

[Module guide](../../README.md) · [Previous lesson](../05_Mathematical_Foundations/README.md) · [Next lesson](../07_Learner_Weight_Alpha/README.md)
