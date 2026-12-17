# Random forests · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](examples/bootstrap_and_voting.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Can a class win most tree votes but lose the forest prediction?

The linked example gives class B probabilities .49, .49 and .99. Hard votes favor A by two to one. Averaging probabilities gives B about .657, so a probability-averaging classifier selects B.

**Follow-up** When are the two rules equivalent for a binary forest? With pure one-hot tree votes and matching tie rules, averaging reproduces the vote fraction.

## 2. Does every row receive out-of-bag predictions from exactly 36.8% of the trees?

No. For n uniform bootstrap draws from n rows, exclusion probability is (1−1/n)ⁿ. At n=5 this is .32768. It approaches .368 for large n. The actual number of excluded trees varies by row.

**Follow-up** With only three trees and large n, how likely is zero OOB votes? Roughly .632³ ≈ .252 assuming independent bootstraps.

## 3. Why might an out-of-bag score be optimistic even though each scored row was excluded?

A sibling record for the same customer may occur inside a bootstrap sample. Target-driven feature selection fitted before the forest can also expose excluded labels. OOB separation operates on sampled rows.

**Follow-up** What validation would fit deployment to new customers? Use a group-based split and fit learned preprocessing inside each training fold.

## 4. Will 10,000 trees remove almost all prediction variance?

For equally variable tree outputs with variance 4 and pairwise correlation .2, the average has variance 4(.2+.8/B). At 10 trees this is 1.12. At 10,000 it is about .8003. Shared variation remains.

**Follow-up** How could you reduce correlation? Try smaller feature subsets and compare validation error because individual trees may also become weaker.

## 5. Can both members of a useful feature pair have low permutation importance?

If two columns carry nearly the same signal, trees using the untouched substitute can retain much of their accuracy after either single-column shuffle. Individual importance may understate the value of the pair.

**Follow-up** How would you test their joint contribution? Shuffle both columns with the same row permutation on held-out data and compare the score drop.

## Further reading

- [Forest probability aggregation and out-of-bag estimation](https://scikit-learn.org/stable/modules/ensemble.html)
- [Permutation importance and correlated features](https://scikit-learn.org/stable/modules/permutation_importance.html)
