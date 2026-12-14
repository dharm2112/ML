# 8 · Multinomial Naive Bayes

Fix a vocabulary [free, lunch, prize]. “free free lunch” becomes [2,1,0]. Term frequency counts occurrences within a document. Document frequency counts documents containing a term, so this document adds only one to the document frequency of free.

Given length L, each token position draws a vocabulary item with class-specific probabilities θ. Grouping all orderings with the same counts gives

$$P(x\mid c,L)=\frac{L!}{\prod_j x_j!}\prod_j\theta_{cj}^{x_j}.$$

The factorial term is shared across classes. The log score becomes log P(c) + Σ xⱼ log θ_cj. Estimate priors using documents and θ using smoothed **token totals**.

## Dry run

Suppose spam has [4,0,3] and ham [1,5,1]. Add one to obtain [5,1,4]/10 and [2,6,2]/10. With equal priors, [2,1,0] yields scores proportional to 0.025 and 0.024. Spam wins narrowly. Repetition matters.

TF-IDF downweights terms occurring across many documents. Nonnegative fractional weights work as a scoring heuristic, though the literal count distribution assumes integers. Sparse dot products keep this efficient. Word order and sarcasm are lost.

## Try it yourself

Score “free lunch” with the same parameters. Explain why removing one occurrence changes the winner.

[Module guide](../../README.md) · [Next lesson](../09_Bernoulli_Naive_Bayes/README.md)
