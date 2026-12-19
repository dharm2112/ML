# 17 · Scikit Learn

**Goal** — Inspect estimators and staged predictions.

Run `python sklearn/projects.py`. [Digits and housing](../../sklearn/projects.py) demonstrate AdaBoostClassifier and AdaBoostRegressor. The default classifier uses stumps. The digits example uses depth four and an 80-tree budget to separate ten classes.

Inside production, try this inspection.

```python
from loan import classifier, data
x, test, y, actual = data()
model = classifier(rounds=20).fit(x, y)
n = len(model.estimators_)
print(n, model.estimator_errors_[:n], model.estimator_weights_[:n])
print(model.predict(test[:3]))
print([p[0] for p in model.staged_predict(test[:3])])
```

The last staged prediction matches predict. The fitted count can be smaller than the budget. Use estimator with a classifier supporting sample_weight. The [1.4 API](https://scikit-learn.org/1.4/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) defaults to SAMME.R. The factory requests SAMME before 1.6 and omits algorithm on newer releases that use discrete SAMME.

## Practice

Change depth while holding the seed fixed. Which first-round error is smaller?

[Module guide](../../README.md) · [Previous lesson](../16_From_Scratch/README.md) · [Next lesson](../18_Advanced_Implementation/README.md)
