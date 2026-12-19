# 8 · Sample Weight Update

**Goal** — Normalize every round.

Each example starts with weight proportional to its current exponential loss. Replacing F by F + αh changes its loss by a factor exp(−αyh). Divide by the sum of the updated weights to restore a distribution.

$$w_i' = \frac{w_i \exp(-\alpha y_i h_i)}{Z},\qquad Z=\sum_j w_j\exp(-\alpha y_jh_j).$$

At α = ln 2, multiply correct weights by 0.5 and mistakes by 2. Four correct rows contribute 4 × 0.1 and one mistake contributes 0.4. Divide each by 0.8. The new weights are [0.125,0.125,0.125,0.5,0.125].

The exact unshrunk step balances total correct and incorrect mass. Multiple mistakes share that mass in proportion to their earlier weights.

## Practice

Use half the vote and verify that the missed row now has weight 1/3.

[Module guide](../../README.md) · [Previous lesson](../07_Learner_Weight_Alpha/README.md) · [Next lesson](../09_Exponential_Loss/README.md)
