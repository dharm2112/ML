# 6 · Derive the additive update

Define empirical risk R(F) = Σᵢ L(yᵢ,F(xᵢ)). Begin with the best constant F₀ = argmin_c Σᵢ L(yᵢ,c). Forward stage-wise fitting freezes earlier trees and selects a new function.

For a trial direction h, Taylor expansion gives

$$R(F+\epsilon h)\approx R(F)+\epsilon\sum_i g_i h(x_i),\quad g_i=\partial_z L(y_i,z)|_{z=F(x_i)}.$$

If every output could move independently we would choose −g. To generalize to unseen rows, project that vector onto a small tree by minimizing Σᵢ(−gᵢ−h(xᵢ))² over candidate trees. CART approximates this search greedily.

## Optimize the step

With half squared error, differentiating Σ(rᵢ−ρhᵢ)²/2 gives Σ(ρhᵢ−rᵢ)hᵢ. Thus the global line search gives ρ = Σrᵢhᵢ / Σhᵢ² for a nonzero direction. In [−4,−2,2,4] with h = [−3,−3,3,3], both sums are 36. The optimal multiplier is one.

Friedman’s tree formulation can instead optimize a separate constant γ for each terminal region R. Minimize Σᵢ∈R L(yᵢ,F(xᵢ)+γ) in that region. Denote the resulting piecewise function by hₘ. Shrink the correction by η to leave room for subsequent trees.

$$F_m(x)=F_{m-1}(x)+\eta h_m(x).$$

Squared loss gives mean residuals. Binary classification uses a curvature-adjusted step. The split score often called Friedman MSE ranks candidate partitions by the separation between group means, weighted by group sizes. This split calculation and final leaf optimization solve distinct problems.

## Practice

Double every proposed h in the line search and recover ρ = 0.5. Show why the unshrunk prediction stays unchanged. What would you do if h were zero everywhere?

[Module guide](../../README.md) · [Next lesson](../07_Gradient_Boosting_Regression/README.md)
