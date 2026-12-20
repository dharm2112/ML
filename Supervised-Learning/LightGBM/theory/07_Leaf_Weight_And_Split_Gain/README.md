# 7 · Leaf Weight And Split Gain

**Goal** — Calculate leaf scores and split gain.

Sum gradients G and Hessians H in one leaf. Its objective is Gw + (H+λ)w²/2 + α|w|. For positive and negative w the L1 term adds slopes +α and −α. Solving on each side gives S(G)=sign(G) max(|G|−α,0) and w*=−S(G)/(H+λ). If |G|≤α the optimum is zero.

Substitution gives the minimized term −S(G)²/[2(H+λ)]. Define A= S(G)²/(H+λ). A split adds one leaf, so its improvement is (Aₗ+Aᵣ−Aₚ)/2−γ.

On our four rows the gradients are [4,2,−2,−4]. The middle split has child sums ±6 and H=2 each. With λ=1 and α=0 the values are −2 and 2. Cutting after row one instead gives gain 6. The example uses the half-scaled objective. Native gain conventions can differ, so tune min_gain_to_split on its own scale.

## Check the calculation

```python
print(.5*(36/3 + 36/3), .5*(16/2 + 16/4))
```

12 versus 6 before a split penalty.

[Explore the implementation](../../from-scratch/histogram.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Which split remains profitable at γ=7?

[Module guide](../../README.md) · [Previous lesson](../06_Gradients_And_Hessians/README.md) · [Next lesson](../08_Histogram_Algorithm/README.md)
