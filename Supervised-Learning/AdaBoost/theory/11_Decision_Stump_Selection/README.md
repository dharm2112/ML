# 11 · Decision Stump Selection

**Goal** — Compare weighted split criteria.

For each feature, sort distinct values and test gaps. Within each child compute class proportions from weight sums. Gini impurity is 1−Σp² and entropy is −Σp log₂p, taking 0 log 0 as zero. Weight each child's impurity by its share of parent mass.

At 2.5 the left child is pure and the right has proportions 2/3 and 1/3. Split Gini is (3/5)(4/9) = 0.267. Entropy is (3/5)(0.918) = 0.551 bits. At 4.5 the left has proportions 3/4 and 1/4. Gini is 0.300 and entropy is 0.649. Both criteria favor 2.5 even though classification errors tie.

After round one the 4.5 cut isolates a pure positive and leaves one positive among seven weight units on the left. Its Gini falls to 3/14. Compare CART's default Gini with the exact error search in [stump](../../from-scratch/boost.py).

## Practice

Compute the updated Gini at 2.5. Check which cut wins.

[Module guide](../../README.md) · [Previous lesson](../10_Complete_Mathematical_Dry_Run/README.md) · [Next lesson](../12_Algorithm_Internals/README.md)
