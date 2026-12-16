# 5 · Regularize the tree and its leaves

For T leaves with weights wⱼ, use

$$\Omega(f)=\gamma T+\tfrac12\lambda\sum_j w_j^2+\alpha\sum_j|w_j|.$$

With weights [−2,2], γ=.5, λ=1 and α=.25, the terms cost 1, 4 and 1 respectively. A split replaces one leaf by two, so the incremental structural cost is γ.

Group the Taylor terms by leaf. Let G be summed gradients and H summed curvature. Each region contributes Gw + (H+λ)w²/2 + α abs(w) before structural cost. L2 increases the effective denominator. L1 contributes slope +α above zero and −α below zero. When abs(G) ≤ α the subgradient can contain zero, making the optimal weight zero.

For G=6, H=2, unpenalized weight is −3. With λ=1 it is −2. Adding α=1.5 reduces it to −1.5. Shrinkage then scales that chosen correction. A depth limit instead removes candidate structures.

Compare [the Wine runs](../outputs/experiments.json). Increasing gamma from 0 to 3 reduced total leaf count from 164 to 93. L1 changed later gradients enough to yield 170 leaves. Stronger penalties need not reduce the number of leaves across every subsequent tree. Look at validation loss for signs of underfitting.

## Practice

Calculate the penalty for weights [0,1,−1] with γ=1, λ=2, α=.5. Adjust one penalty at a time in [experiments.py](../15_Sampling_and_Feature_Selection/experiments.py).

[Course guide](../README.md) · [Next lesson](../06_Gradient_and_Hessian/lesson.md)
