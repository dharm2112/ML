# NumPy classifiers

Run `python naive_bayes.py` here. [The implementation](naive_bayes.py) uses dense finite matrices with one numeric or string label per row. Classifiers share the same fit and prediction interface.

```python
from naive_bayes import MultinomialNB

model = MultinomialNB(alpha=1).fit([[3, 0], [0, 3]], ["spam", "ham"])
print(model.classes_)                 # ham, spam
print(model.predict_proba([[1, 0]]))  # 0.2, 0.8
```

Use nonnegative inputs for MultinomialNB, exact zeros and ones for BernoulliNB and continuous measurements for GaussianNB. Positive smoothing is required here. The teaching implementation stores dense arrays and fits in one batch. Use [the parity tests](../production/tests/test_models.py) to check calculations.
