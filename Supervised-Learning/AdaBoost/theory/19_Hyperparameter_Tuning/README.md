# 19 · Hyperparameter Tuning

**Goal** — Tune depth, leaf size, rounds and rate.

The [training grid](../../production/loan.py) tests depth 1 or 2, minimum leaf counts 1 or 8, rates 0.3 or 1 and 20 or 60 stages. That gives 16 configurations, 48 fold fits and one final refit on 450 rows.

Depth two permits interactions. A larger leaf minimum prevents splits isolating a single record. A smaller rate slows weight changes, often requiring more rounds. Equal products of rate and rounds can lead to different later trees because the weights evolve differently.

[The saved search](../../outputs/loans.json) selected depth 2, minimum leaf size 8, rate 0.3 and 60 rounds by validation ROC-AUC. Inspect the variation across folds before expanding the grid.

## Practice

Add a third learning rate. How many fits will the three-fold search require including refit?

[Module guide](../../README.md) · [Previous lesson](../18_Advanced_Implementation/README.md) · [Next lesson](../20_Model_Evaluation/README.md)
