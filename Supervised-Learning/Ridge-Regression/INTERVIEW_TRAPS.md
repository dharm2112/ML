# Ridge regression · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](from-scratch/ridge_regression.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Why can identical alpha values produce different scratch and sklearn fits?

This repository’s scratch solver minimizes mean squared error plus α times the squared coefficient norm. sklearn Ridge uses the sum of squared errors. Multiplying the first objective by n gives the matching sklearn penalty nα. With 80 rows and scratch α=.1, try sklearn α=8.

**Follow-up** What else must match? Scaling, rows, sample weights and intercept treatment. The conversion assumes equal weights.

## 2. If you duplicate every row, does Ridge give the same fit?

For the summed-loss objective, duplicating all rows doubles the data term while leaving the penalty unchanged. This is equivalent to halving alpha on the original data. Double alpha on the duplicated data to recover the old optimum.

**Follow-up** What about a mean-loss objective? Uniform duplication leaves that objective unchanged.

## 3. How does Ridge share credit between identical columns?

If two identical columns need a combined coefficient of 6, (3,3) costs 18 in squared norm and (6,0) costs 36. With a positive equal penalty, Ridge prefers the equal split for that fixed total.

**Follow-up** Is duplicating a feature harmless? No. Splitting the weight reduces the effective penalty on that direction.

## 4. Can Ridge give a coefficient of exactly zero?

Yes. For centered, mutually orthogonal predictors the coefficient is the feature–target dot product divided by the feature squared norm plus alpha. A zero numerator yields exactly zero. Ridge generally shrinks continuously without a threshold interval.

**Follow-up** Can you use nonzero coefficients as a selection rule? Tiny values survive, so validate a separate selection criterion.

## 5. What happens to the intercept as alpha grows very large?

With an unpenalized intercept and finite fixed data, slopes approach zero and predictions approach the training target mean. For [2,4,9] that constant is 5.

**Follow-up** What if the model has no intercept? With all coefficients shrinking to zero, predictions approach zero in the model’s target coordinates.

## Further reading

- [Ridge objective and solvers](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [Regularization in linear models](https://scikit-learn.org/stable/modules/linear_model.html)
