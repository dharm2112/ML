# 3 · Bayes’ theorem and evidence

The same joint event can be counted from either direction.

$$P(C,X)=P(X\mid C)P(C)=P(C\mid X)P(X)$$

Divide by positive evidence. For exhaustive, mutually exclusive classes the law of total probability gives

$$P(C=c\mid X=x)=\frac{P(x\mid c)P(c)}{\sum_j P(x\mid j)P(j)}.$$

In the previous table, spam contributes 0.20 × 0.60 = 0.12 and ham contributes 0.80 × 0.05 = 0.04. Evidence is 0.16. The spam posterior is 0.75. A likelihood of 0.60 answers a different question.

## Three classes

With priors (0.5, 0.3, 0.2) and likelihoods (0.2, 0.5, 0.25), the joint scores are (0.10, 0.15, 0.05). Divide by 0.30 to obtain (1/3, 1/2, 1/6). The middle class wins under equal error costs, even though the first was initially more common.

X can represent a whole vector. Estimating its joint likelihood is the difficult part. [Run the arithmetic](../../examples/probability.py).

## Try it yourself

Change the spam prior to 0.01 and the ham prior to 0.99. Keep both likelihoods fixed. Explain why the decision reverses.

[Module guide](../../README.md) · [Next lesson](../04_Conditional_Independence/README.md)
