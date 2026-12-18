# 4 · Choose and differentiate a loss

Let z be the current raw prediction and r = y−z. The regression direction is −∂L/∂z = ∂L/∂r because ∂r/∂z = −1. Average row losses to obtain an empirical objective.

| Row loss | Direction to fit | Example with r = 2 |
|---|---|---|
| Squared r² | 2r | Loss 4, direction 4 |
| Half squared r²/2 | r | Loss 2, direction 2 |
| Absolute abs(r) | sign(r) | Loss 2, direction 1 |
| Huber, quadratic up to δ then δ(abs(r)−δ/2) | Clip r to [−δ,δ] | At δ=1, loss 1.5, direction 1 |
| Pinball max(qr,(q−1)r) | q for positive r, q−1 for negative r | At q=.8, loss 1.6, direction .8 |

The two branches of Huber match in value and slope at δ. Absolute and pinball losses have a corner at zero. We choose zero from their valid subgradients. Squared loss targets the conditional mean. Absolute targets the median. Pinball weights underestimates more heavily when q exceeds 0.5.

## Classification

For y in {0,1}, insert p = sigmoid(z) into −y log p − (1−y) log(1−p). This gives log(1+exp z)−yz, with derivative p−y. For y=1 and z=0, loss is log 2 and direction 0.5. Bernoulli deviance against the saturated model is twice the summed log loss. Check the scaling before comparing software.

For labels t in {−1,+1}, exponential loss exp(−tz) has direction t exp(−tz). At t=1 and z=0 both equal one. Large negative margins receive enormous influence.

For multiclass scores, cross-entropy is log Σ exp(zₖ) minus the true class score. Differentiation gives softmax minus the one-hot target. Three equal scores give loss log 3 and direction [−1/3,2/3,−1/3] for the middle class.

![Losses and negative derivatives](../../outputs/visualizations/losses.png)

[NumPy calculations](../../examples/losses.py) use logaddexp and shifted softmax to avoid overflow.

## Practice

Repeat the regression table at r = −2. Validate one gradient by comparing losses at z ± 0.000001 away from a corner.

[Module guide](../../README.md) · [Next lesson](../05_Residuals_and_Pseudo_Residuals/README.md)
