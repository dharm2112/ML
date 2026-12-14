# 6 · Zero frequencies and additive smoothing

Suppose a vocabulary has four terms. One class has counts [8, 2, 0, 0]. Under maximum likelihood, a single occurrence of the third term rules out this class regardless of its other clues.

Give each term α pseudo-counts. Summing the adjusted counts produces the denominator.

$$\theta_{cj}=\frac{N_{cj}+\alpha}{N_c^{tokens}+\alpha V}.$$

With α = 1 (Laplace), the probabilities become [9, 3, 1, 1]/14. With α = 0.5 (Lidstone), the third probability is 0.5/12. Increasing α eventually flattens all four probabilities toward 1/4. A huge vocabulary can make even small α dominate observations.

![Class probabilities with different smoothing strengths](../../outputs/visualizations/smoothing.png)

A term missing only in one class still has a vocabulary column. A term missing from the entire fitted vocabulary is discarded by CountVectorizer. Smoothing cannot create a missing column or repair dependence. Choose α on training folds.

## Try it yourself

Keep 10 tokens and α = 1. Increase V from 4 to 1000. Compute the total pseudo-count mass and the probability of the most frequent word.

[Module guide](../../README.md) · [Next lesson](../07_Gaussian_Naive_Bayes/README.md)
