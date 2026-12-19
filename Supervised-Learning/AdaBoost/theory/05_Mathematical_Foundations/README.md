# 5 · Mathematical Foundations

**Goal** — Read labels, margins and weights.

Write labels and predictions as −1 or +1 so their product is +1 for agreement and −1 for disagreement. If all N rows start equally and their weights sum to 1, then Nw = 1 gives w = 1/N.

Let F be the accumulated signed vote. The margin m = yF tells us whether the vote supports the truth. Exponential loss exp(−m) gives 0.368 at m = 1 and 2.718 at m = −1. Before training F = 0, so all losses equal 1.

The natural logarithm undoes exponentiation. If exp(2α) = 4, taking logs gives 2α = ln 4. Use Python’s math.exp and math.log to check.

## Practice

Recode labels 0 and 1 with 2y−1. Why would a zero label break the exponential update?

[Module guide](../../README.md) · [Previous lesson](../04_AdaBoost_Workflow/README.md) · [Next lesson](../06_Weighted_Error/README.md)
