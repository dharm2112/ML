# 4 · AdaBoost Workflow

**Goal** — Trace fitting and prediction.

Start with equal weights. Fit one rule, measure its weighted mistakes, compute its vote and update every row. Normalize weights to sum to one before fitting the next rule. Stop at the budget, a perfect fit or a failure to improve on chance.

For our five rows, the first rule gets a vote of 0.693. The second gets 0.973. At x = 3 they disagree, so the second wins until a third rule joins.

At prediction time an unseen row passes through each stored rule. Add the signed votes and take the sign. No true label or training weight is needed. Compare fit and decision_function in [Boost](../../from-scratch/boost.py).

## Practice

At x = 5 the first two stumps both vote positive. Calculate their combined score.

[Module guide](../../README.md) · [Previous lesson](../03_Decision_Stumps/README.md) · [Next lesson](../05_Mathematical_Foundations/README.md)
