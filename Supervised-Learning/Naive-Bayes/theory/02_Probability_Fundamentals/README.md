# 2 · Probability from counts

Draw one of 100 messages uniformly. The experiment is the draw, the sample space contains 100 message IDs, and an event is a subset of IDs.

| Class | Contains free | Other | Total |
|---|---:|---:|---:|
| Spam | 12 | 8 | 20 |
| Ham | 4 | 76 | 80 |
| Total | 16 | 84 | 100 |

The joint probability of spam and free is 12/100. Sum over classes to get the marginal P(free) = 16/100. Restrict to spam to get the conditional P(free given spam) = 12/20. Independence would require the joint to equal 0.20 × 0.16. The observed 0.12 shows dependence.

A discrete distribution divides unit mass across outcomes. A continuous density assigns mass through integration. A prior describes class frequencies before reading a message. A likelihood measures how well a class explains the observed features. A posterior revises the prior after reading them.

## Estimating a rate

For k successes in n trials, the log likelihood up to a constant is k log p + (n−k) log(1−p). Equating its derivative k/p − (n−k)/(1−p) to zero gives the MLE k/n for an interior optimum. With a Beta(2,2) prior the exponents each increase by one, so the MAP estimate is (k+1)/(n+2). For 12 of 20, these are 0.60 and 0.591.

## Try it yourself

Compute P(ham given free) by restricting the table to its first numeric column. Check that the two posterior probabilities sum to one.

[Module guide](../../README.md) · [Next lesson](../03_Bayes_Theorem/README.md)
