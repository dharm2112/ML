# 9 · Exponential Loss

**Goal** — Connect stagewise fitting to weighted error.

Start with mean loss L(F) = Σ exp(−yᵢFᵢ)/N. Divide each term by the sum of all terms to obtain the current weights. Holding earlier trees fixed gives

$$\frac{L(F+\alpha h)}{L(F)}=\sum_i w_i e^{-\alpha y_i h_i}=(1-\epsilon)e^{-\alpha}+\epsilon e^{\alpha}.$$

For any fixed positive α, the coefficient of ε is exp(α)−exp(−α) > 0. Minimizing weighted mistakes therefore minimizes this ratio. Next minimize over α using [lesson 7](../07_Learner_Weight_Alpha/README.md). Substitution gives Z = 2√(ε(1−ε)).

At ε = 0.2 the ratio is 0.8. Earlier votes stay fixed, which makes this forward-stagewise additive fitting. A CART impurity split can approximate the rule search.

## Practice

Compute L after a second step with ε = 0.125, starting at L = 1.

[Module guide](../../README.md) · [Previous lesson](../08_Sample_Weight_Update/README.md) · [Next lesson](../10_Complete_Mathematical_Dry_Run/README.md)
