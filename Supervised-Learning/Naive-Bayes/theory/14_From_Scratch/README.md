# 14 · Build three classifiers with NumPy

Open [naive_bayes.py](../../from-scratch/naive_bayes.py). A training matrix has shape (rows, features). The label vector has one entry per row.

1. Validate shapes and finite values. Sort unique labels and count each class. Save log(count/total).
2. Group rows by label. Gaussian uses column means and variances. Multinomial sums columns. Bernoulli sums binary columns and also saves absent log probabilities.
3. Produce one log likelihood per observation and class. Multiplying an n × d count matrix by the transpose of a C × d parameter table gives n × C scores.
4. Broadcast the prior across rows, subtract the row maximum and normalize. Map the winning column back through `classes_`.

## Trace the example

Spam rows [2,0], [1,0] total [3,0]. Ham totals [0,3]. With α = 1, the first token has probabilities 4/5 and 1/5. Equal priors give P(spam given [1,0]) = 0.8. Bernoulli also scores the missing second term, yielding 0.9.

Debug by checking row sums of posteriors, label order, class counts and tiny hand calculations. A Bernoulli parameter row need not sum to one because each column describes a separate experiment.

## Try it yourself

Add a third class and predict a zero vector. Test repeated counts, constant columns and the wrong feature width. Compare your reasoning with [the tests](../../production/tests/test_models.py).

[Module guide](../../README.md) · [Next lesson](../15_Scikit_Learn/README.md)
