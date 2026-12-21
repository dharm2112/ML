# 3 · Internal Working

**Goal** — Trace a permutation and symmetric tree.

## One training round

1. Separate training and validation rows. Mark categorical fields by name. Keep numerical missing values as NaN and give missing categories a stable string.
2. Quantize continuous values into intervals using training borders. A border at 50 separates 45 from 70. More borders can preserve fine differences but require more split evaluations.
3. Build categorical candidates. Low-cardinality features can use one-hot tests. Others may use CTRs, including combinations such as plan × region. Rare combinations need smoothing.
4. Estimate gradients. For ordered boosting, conceptually evaluate row σᵢ with the previous ensemble fitted on σ₁ through σᵢ₋₁. The gradient for squared loss is Fₜ₋₁,ᵢ₋₁(xᵢ)−yᵢ. The label is needed for the derivative, but the prediction used to compute it excludes the row. The library shares work across prefixes.
5. Score candidate tests across the current leaves. The default symmetric tree applies one shared test per level. Fit leaf corrections, shrink them and repeat. Use validation loss to select tree count.

## Read a tree

Suppose level one asks whether charge exceeds 50 and level two asks whether calls exceed 2. The second question applies on both branches. A customer with charge 70 and one call follows bits 1,0. Our implementation reads those as binary 10, leaf 2. Depth d gives up to 2ᵈ slots. Some may be empty. Shared tests simplify scoring but can waste capacity on a branch that needs a different question.

During inference the model uses saved borders, training-derived statistics and leaf values. It does not need the customer's future outcome. Ordered target statistics concern features. Ordered boosting concerns the prediction used for a gradient. Plain boosting can still use ordered categorical statistics.

## Check the calculation

```python
print([2*int(charge>50)+int(calls>2)
       for charge,calls in [(40,1),(40,3),(70,1),(70,3)]])
```

The four examples visit slots 0, 1, 2 and 3 in the teaching convention.

[Explore the implementation](../../from-scratch/ordered.py)

## Practice

How would you prevent future information leaking into a time-ordered evaluation?

[Module guide](../../README.md) · [Previous lesson](../02_Mathematical_Intuition/README.md) · [Next lesson](../04_From_Scratch/README.md)
