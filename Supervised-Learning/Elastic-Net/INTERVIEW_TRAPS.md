# Elastic Net · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](from-scratch/elastic_net.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Does a mixing ratio of .5 make the two penalty costs equal?

Under sklearn’s convention the cost is αr times the L1 norm plus α(1−r)/2 times the squared L2 norm. At α=1, r=.5 and w=[1,1], the two costs are 1 and .5. Equal mixing parameters need not imply equal costs.

**Follow-up** What happens when you double w? The L1 cost doubles and the squared L2 cost quadruples.

## 2. How do you convert separate penalties into alpha and l1_ratio?

For a target penalty a times L1 plus b/2 times squared L2, choose α=a+b and r=a/(a+b) when the sum is positive. With a=.3 and b=.7 use α=1 and r=.3.

**Follow-up** What if both are zero? The mix is irrelevant. Use an ordinary least-squares solver.

## 3. Is l1_ratio=0 identical to sklearn Ridge with the same alpha?

Elastic Net uses SSE/(2n) plus α/2 times the squared norm at ratio zero. Multiplying by 2n yields sklearn Ridge alpha nα. With 50 rows and α=.02 the matching Ridge alpha is 1.

**Follow-up** Which solver would you choose for pure L2? Ridge avoids the coordinate-descent limitations near zero mixing.

## 4. Why should correlated variables share coefficients?

For identical columns with a fixed positive combined coefficient, redistributing the total without changing signs preserves the L1 cost. A positive L2 term prefers equal weights. For a total of 4, (2,2) has squared norm 8 versus 16 for (4,0).

**Follow-up** Does this guarantee both survive for nearly identical columns? No. Partial correlation, noise and the chosen penalties matter.

## 5. What is wrong with tuning only l1_ratio while keeping alpha fixed?

Changing the ratio simultaneously changes the absolute strength of both penalties. The best overall penalty can differ dramatically across mixtures. Compare pairs of alpha and ratio on the same folds with fold-local scaling.

**Follow-up** If two settings tie on error, how would you choose? Check feature stability, prediction variability and the cost of collecting retained inputs.

## Further reading

- [ElasticNet objective, mixing and solver behavior](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html)
- [Ridge loss normalization](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
