# 9 · Bernoulli Naive Bayes

Each feature describes an event such as “contains a link”. A document with ten links and one with a single link both set this flag to one. With threshold t, use 1 when x > t and 0 otherwise. In scikit-learn `binarize=None` expects pre-binarized values.

If D_cj of N_c documents contain term j, add α to both the present and absent outcomes. The presence probability becomes p_cj = (D_cj + α)/(N_c + 2α).

$$\log P(x\mid c)=\sum_j[x_j\log p_{cj}+(1-x_j)\log(1-p_{cj})].$$

For two features with probabilities (0.8,0.9) under A and (0.6,0.2) under B, observation [1,0] has likelihood 0.08 under A and 0.48 under B. The missing second feature reverses the preference from the first. With equal priors B gets 6/7.

Presence can be useful for short messages where repetition adds little. Many irrelevant missing terms can dominate. A zero vector still carries absence evidence, unlike a multinomial zero vector.

## Try it yourself

Recalculate for [1,1]. Compare `CountVectorizer(binary=True)` with thresholding raw counts at one. Which words survive in “free free lunch”?

[Module guide](../../README.md) · [Next lesson](../10_Categorical_Naive_Bayes/README.md)
