# 4 · The conditional independence assumption

Apply the chain rule inside class c.

$$P(x_1,x_2,x_3\mid c)=P(x_1\mid c)P(x_2\mid x_1,c)P(x_3\mid x_1,x_2,c).$$

Naive Bayes replaces each factor by P(xᵢ given c). Two words can occur together often across all messages simply because both are common in spam. The relevant test is whether they still predict each other **within spam and within ham**. Marginal independence alone gives no such guarantee.

For d binary indicators a full table needs 2ᵈ−1 free probabilities per class. The product model needs d. That reduction makes sparse data practical.

## Will we play cricket?

Of six play days, four are sunny and five calm. Of four rest days, one is sunny and two calm. Add one count per binary outcome. For sunny and calm, the scores are 0.6 × 5/8 × 6/8 and 0.4 × 2/6 × 3/6. Normalization gives 80.84% for play.

A bag of words drops order. Duplicating the indicator for “free” squares its class likelihood, moving the spam posterior from 75% to 97.3% without new information. The predicted class survives while confidence changes dramatically.

## Try it yourself

Construct an XOR table in which each input alone is uninformative. Compare the product model with a tree that splits twice.

[Module guide](../../README.md) · [Next lesson](../05_Mathematical_Foundation/README.md)
