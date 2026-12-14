# 10 · Categorical Naive Bayes

A customer arrives through one channel and has one membership status. Each column has its own set of mutually exclusive outcomes. Integer codes index a table. Their distances have no meaning. Treating them as Gaussian measurements would impose an arbitrary ordering.

For feature j with Kⱼ possible outcomes and class count N_c, count how many rows of class c have value k.

$$P(x_j=k\mid c)=\frac{N_{cjk}+\alpha}{N_c+K_j\alpha}.$$

Multiply one probability per column. Multinomial NB instead pools token counts across a shared vocabulary.

## Unknown channels

In [customer_model](../../sklearn/nb_demo.py), three buyers are returning and three nonbuyers are new. The encoder reserves zero for unknown values. `min_categories=3` allocates three slots per column. A new mobile channel contributes 1/6 to both classes after Laplace smoothing. Returning contributes 4/6 for buyers and 1/6 for nonbuyers. Equal priors give a purchase probability of 0.8.

An unseen code beyond the fitted table raises an error. A reserved level must exist during training. With unequal class sizes even an unused category can change the odds.

## Try it yourself

Predict for an unknown channel and unknown status. Then add a fourth buyer and explain how the prior and both denominators change.

[Module guide](../../README.md) · [Next lesson](../11_Complement_Naive_Bayes/README.md)
