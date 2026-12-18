# 8 · Classification in raw score space

A probability must stay inside [0,1]. Use the unrestricted score F = log(p/(1−p)). Its inverse is p = 1/(1+exp(−F)). Minimizing the constant binary cross-entropy gives Σ(p−y)=0, so initialize with the training prevalence turned into a logit. Pure-class data require special handling because the logit diverges.

## One complete iteration

Take labels [0,0,1,1]. The prevalence is 0.5 and F₀ = 0. The negative gradients are [−0.5,−0.5,0.5,0.5]. A regression stump separates the first two from the last two.

For the sum of binary log losses in a leaf, the first derivative is Σ(p−y) and the second is Σp(1−p). One Newton step from zero gives

$$\gamma_R=\frac{\sum_{i\in R}(y_i-p_i)}{\sum_{i\in R}p_i(1-p_i)}.$$

The two steps are −1/0.5 and 1/0.5. At η=0.5 the updated logits are −1 and 1, giving probabilities 0.269 and 0.731. A 0.5 threshold predicts the correct classes. A threshold of 0.8 predicts all negatives. Friedman’s alternative half-log-odds convention uses different factors of two. Keep the loss and link consistent.

## Multiclass extension

Compute softmax probabilities from K raw scores. Subtract the row maximum before exponentiation. Freeze all probabilities for that stage and fit one regression tree per class to indicator minus probability. A common Friedman diagonal approximation scales the corresponding binary-like leaf ratio by (K−1)/K. The classes share a denominator, so the full Hessian couples their updates. In [the Iris example](../../sklearn/classic.py), 15 stages times three classes gives 45 trees.

![Probability boundaries at increasing stage counts](../../outputs/visualizations/boundaries.png)

## Practice

For a leaf with labels [1,0,1] and probabilities [0.4,0.2,0.7], calculate Σ(y−p) and Σp(1−p). Apply a 0.1 step to the first logit.

[Module guide](../../README.md) · [Next lesson](../09_Base_Learners/README.md)
