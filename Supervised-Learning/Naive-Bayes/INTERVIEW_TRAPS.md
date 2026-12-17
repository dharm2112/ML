# Naive Bayes · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](examples/projects.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Can the predicted class stay correct while confidence becomes misleading?

Yes. With prior odds 1 and a clue whose likelihood ratio is 3, posterior odds are 3 and probability is .75. Duplicating the exact clue makes a product model report odds 9 and probability .9 without adding information.

**Follow-up** Which metrics expose the problem? Check held-out log loss and a reliability curve alongside classification accuracy.

## 2. Does Laplace smoothing give every unseen word a probability?

It smooths entries of the fitted vocabulary. A term seen only in ham can get a positive spam likelihood. A token absent from the entire fitted vocabulary has no column in CountVectorizer and is ignored at transformation time.

**Follow-up** What should production monitor? Track the fraction of messages that yield no recognized terms and investigate shifts in language or tokenization.

## 3. Will an empty document always return the class prior?

Multinomial NB adds no token evidence for a zero vector, so the posterior reduces to the prior. Bernoulli NB also scores absent features. With equal priors and presence probabilities .9 and .2, absence favors the second class by .8/.1 = 8.

**Follow-up** Can dropping a vocabulary column change a Bernoulli prediction even when the word is absent? Yes. It removes one absence factor.

## 4. Do correlated features automatically violate the model assumption?

The relevant condition is independence given the class for the usual feature-product formulation. Two indicators may both be common in spam and rare in ham. Mixing the classes can create marginal correlation even when the indicators are independent within each class.

**Follow-up** Is zero correlation within classes enough? No. Nonlinear dependence can remain, and pairwise independence need not imply joint independence.

## 5. Why can two positive densities produce a negative log score or a density above one?

A Gaussian density is measured per unit of the feature. A narrow Gaussian with standard deviation .1 has peak density about 3.99. Densities below one have negative logs, and a normalized class posterior remains between zero and one.

**Follow-up** What happens to a Gaussian feature with zero within-class variance? Provide a variance floor or remove a constant column and inspect the resulting confidence.

## Further reading

- [Naive Bayes assumptions and variants](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [Avoiding vocabulary leakage](https://scikit-learn.org/stable/common_pitfalls.html)
