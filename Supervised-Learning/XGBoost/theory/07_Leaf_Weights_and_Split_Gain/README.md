# 7 · Choose a split by hand

For a leaf, minimize Gw+(H+λ)w²/2. Setting the derivative to zero gives w*=−G/(H+λ). With L1, replace G by S(G)=sign(G)max(abs(G)−α,0). For G=6, H=2, λ=1, α=1.5, S=4.5 and w*=−1.5.

Substitution gives the minimized value −S²/[2(H+λ)]. Define B as its positive magnitude. A split replaces the parent with two children and costs one extra γ.

$$Gain=\tfrac12\left[\frac{S_L^2}{H_L+\lambda}+\frac{S_R^2}{H_R+\lambda}-\frac{S_P^2}{H_P+\lambda}\right]-\gamma.$$

## Evaluate every candidate

Use x=[0,1,2,3], y=[2,4,8,10], initial 6, λ=1 and α=γ=0. Gradients are [4,2,−2,−4], Hessians all one. Parent (G,H)=(0,4) has B=0.

| Left rule | Left G,H | Right G,H | Left B | Right B | Gain |
|---|---|---|---:|---:|---:|
| x < 1 | 4,1 | −4,3 | 4 | 2 | 6 |
| x < 2 | 6,2 | −6,2 | 6 | 6 | 12 |
| x < 3 | 4,3 | −4,1 | 2 | 4 | 6 |

At x < 2, the two optimal corrections are −6/3 and +6/3. A rate of .5 gives [5,5,7,7]. A minimum child weight of 3 rules out every split. Under the paper convention here, γ=12 leaves no positive net gain. [The scratch tests](../../production/tests/test_newton.py) check these cases. Engine dump gain can use the unhalved score, so compare conventions before using a numerical gamma threshold.

## Practice

Set α=1. Recompute the middle gain as 25/3. Check both outside cuts and confirm the winner. Then choose γ large enough to reject all three.

[Course guide](../../README.md) · [Next lesson](../08_Tree_Construction/README.md)
