# 9 · Missing values and sparse features

A room count of zero is observed. An absent room count is unknown. Changing the representation can change which branch a row follows.

Suppose observed children have (G,H)=(4,2) and (−3,2), with missing group (−1,1). Set λ=1 and α=γ=0. The parent gradient is zero. Sending missing left gives 9/8 + 9/6 = 2.625. Sending missing right gives 16/6 + 16/8 = 4.667. The better default is right. Different nodes can learn different defaults.

A dense matrix stores every entry. CSR stores nonempty entries with row offsets and column indices. CSC organizes them by column. Tree boosters treat absent sparse entries as missing. Dense numeric zeros are ordinarily valid values. An explicitly stored sparse zero may disappear during sparse cleanup. Keep the representation consistent throughout training and serving.

The [missing-value lab](../10_Quantile_Sketch_and_Histogram/splits.py) drops every fifth measurement and fits the median on training rows only. Native routing achieved MAE .101 versus .121 after imputation on this split. The small text example fits CSR and predicts CSC. A query with only unseen or weak terms can follow default branches. Inspect the learned vocabulary before interpreting its output.

## Practice

Build a column [0,1,NaN,0]. Compare paths for dense 0 versus NaN and after conversion to CSR. Examine the [NumPy default-routing test](../24_Production/tests/test_newton.py).

[Course guide](../README.md) · [Next lesson](../10_Quantile_Sketch_and_Histogram/lesson.md)
