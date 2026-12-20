# 5 · Mathematical Foundations

**Goal** — Derive the local objective.

For predictions F and labels y, minimize Σᵢ ℓ(yᵢ,Fᵢ) + Σₖ Ω(fₖ). Earlier trees are fixed when adding f. Taylor-expand each loss around F and discard terms independent of f.

$$Q(f)=\sum_i[g_i f(x_i)+\tfrac12 h_i f(x_i)^2]+\Omega(f)$$

Here g and h are the first and second derivatives with respect to the raw prediction. Curvature controls how far a gradient step should travel. A common teaching penalty is γ times the leaf count plus λ/2 times squared leaf scores.

At F=6 and y=2, g=4 and h=1 for half squared loss. A step of −2 changes the loss by −8+2. This expansion is exact for a quadratic.

## Check the calculation

```python
print(4*(-2) + .5*(-2)**2)
```

−6, matching the change from loss 8 to 2.

[Explore the implementation](../../from-scratch/histogram.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Which terms disappear because earlier trees are fixed?

[Module guide](../../README.md) · [Previous lesson](../04_Tree_Growth_Strategies/README.md) · [Next lesson](../06_Gradients_And_Hessians/README.md)
