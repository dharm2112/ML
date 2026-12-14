# 11 · Complement Naive Bayes

In a small minority class, one unusual message can dominate its word counts. Complement NB asks how characteristic the document is of **all the other classes**. Large complementary samples can stabilize estimates. Evaluate rare-class recall to see whether this helps.

For class c, sum feature counts over classes other than c. Smooth the resulting distribution and take negative logs.

$$q_{cj}=\frac{\alpha+\sum_{k\ne c}N_{kj}}{V\alpha+\sum_i\sum_{k\ne c}N_{ki}},\qquad w_{cj}=-\log q_{cj}.$$

Choose the largest dot product x·w_c. A token rare outside c adds a large score. With `norm=True` divide each weight vector by the sum of its absolute entries. This second normalization can change the ranking.

If nonspam counts are [1,7] for [prize,meeting], add one to get [0.2,0.8]. The spam weights are about [1.609,0.223]. Two occurrences of prize contribute 3.218 before normalization.

The weights describe a complement. Treat normalized class scores cautiously as probabilities. Compare log loss as well as F1. See [Rennie and colleagues](https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf).

## Try it yourself

Compute normalized weights for the example. Refit the spam project with norm=False and compare average precision and log loss.

[Module guide](../../README.md) · [Next lesson](../12_Naive_Bayes_Comparison/README.md)
