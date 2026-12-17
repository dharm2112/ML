# Logistic regression · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](examples/threshold_analysis.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. If a coefficient is log 2, does the probability double?

A one-unit increase doubles the odds when other features stay fixed and there is no relevant interaction. A starting probability .2 has odds .25. Doubling to .5 gives probability .5/1.5 = .333.

**Follow-up** What happens at .8? Odds 4 become 8, giving 8/9 ≈ .889. The probability change depends on the starting point.

## 2. Why might a perfectly classified dataset fail to converge?

With complete separation, multiplying a separating coefficient vector by larger positive constants pushes unregularized log loss toward zero. A finite maximum-likelihood solution may not exist. Check separation before increasing the iteration budget.

**Follow-up** What does a finite L2 penalty do? It charges for large slopes, providing a finite trade-off under the usual two-class setup.

## 3. When is .5 the wrong threshold even for calibrated probabilities?

Suppose a false negative costs 9 and a false positive costs 1. Predict positive when 1−p is less than 9p, giving p>.1. This assumes constant costs and zero cost for correct decisions.

**Follow-up** Can you choose the winning threshold from the linked test table? Use it for illustration. Choose on validation predictions and reserve fresh test data for evaluation.

## 4. Does changing the threshold change ROC-AUC?

With the same continuous scores, changing a cutoff changes the confusion matrix at one operating point. The ranking and its ROC-AUC are unchanged. Passing hard labels to the metric discards ranking information.

**Follow-up** Can two models have identical AUC and different log loss? Yes. A strictly increasing transformation preserves ordering while changing probabilities.

## 5. Do class weights simply move the intercept?

In an ideal correctly specified population model, multiplying positive loss by k shifts optimal log odds by log k. With k=4 and true p=.2 the weighted target becomes .5. Regularization, finite data and model misspecification can also change slopes.

**Follow-up** Should weighted scores be used directly as event rates? Check calibration on representative, unweighted validation data first.

## Further reading

- [LogisticRegression and inverse penalty strength](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Decision thresholds and validation](https://scikit-learn.org/stable/modules/classification_threshold.html)
