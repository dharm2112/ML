# Lasso regression · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](examples/feature_selection.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. What precisely makes a Lasso coefficient zero?

With loss SSE/(2n), let r be the residual after removing the other features’ contributions. The coordinate update is zero when abs(xᵀr/n) ≤ α. For a normalized column, correlation .18 and α=.2 give zero. Correlation .26 gives .06.

**Follow-up** What changes for an unnormalized column? Divide the soft-thresholded value by xᵀx/n.

## 2. Can two different feature sets be equally optimal?

Identical columns with a fixed combined positive coefficient of 4 give the same predictions and L1 penalty for (4,0), (2,2) or (0,4). A solver may return one of several valid solutions.

**Follow-up** How do you assess selection reliability? Refit on resamples and report selection frequencies for correlated groups.

## 3. Can an important predictor receive zero weight?

Yes. A correlated substitute can carry the useful information. The coefficient also depends on scaling and penalty strength. A zero says the fitted penalized model did not need a separate contribution at that setting.

**Follow-up** How would you investigate? Remove the whole correlated group and compare held-out performance with the full pipeline.

## 4. Can you run Lasso once on all rows before cross-validation?

That leaks target information because the validation labels influenced feature selection. Fit scaling, Lasso selection and the downstream estimator inside each training fold.

**Follow-up** What if you also choose alpha by CV? Use nested validation or reserve a final untouched test set for the selection process.

## 5. Does increasing alpha guarantee that selected features disappear in a fixed order?

The total L1 norm at the optimum cannot increase as alpha increases, but individual coefficients can change direction or leave and re-enter the active set with correlated predictors.

**Follow-up** What should you plot? Trace each coefficient over a grid of penalties alongside validation error, using consistent feature scaling.

## Further reading

- [Lasso objective and coordinate descent](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
- [Feature selection inside validation folds](https://scikit-learn.org/stable/common_pitfalls.html)
