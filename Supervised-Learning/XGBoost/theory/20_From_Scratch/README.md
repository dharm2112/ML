# 20 · Build a Newton tree ensemble in NumPy

[newton.py](../../from-scratch/newton.py) uses NumPy and a dataclass. You can read it in execution order.

1. `fit` checks labels and initializes a mean or a logit. With 30 positives in 100 rows, the latter is log(3/7)=−.8473.
2. `derivatives` creates gradient and curvature vectors. `stats` soft-thresholds their sums. For G=4, H=2, α=1 and λ=1, weight is −1 and potential reduction 1.5.
3. `candidates` checks all observed cut values and missing directions. For each child enforce min_child_weight, subtract parent benefit and charge gamma.
4. `grow` recursively chooses the best positive split. A terminal node stores the unscaled weight. With no useful split the root can still contribute a constant.
5. Replay each tree with `predict_one`. Add η times its output to the raw score. Record mean training loss after each round. Apply sigmoid once for binary probabilities.

The first demonstration prints gains [6,12,6] and updated predictions [5,5,7,7]. Generated noisy inputs then exercise both tasks, including missing measurements. On 50 held-out rows the demonstration produced MAE .535 and binary accuracy .90.

This exhaustive version allocates new masks per threshold, so one high-cardinality feature can require quadratic work at the root. It omits histogram compression, sample weights, multithreading, categorical handling and distributed training. Node thresholds can differ from exact engine midpoints on new rows. The [tests](../../production/tests/test_newton.py) compare aligned training predictions with the library and check missing routes, regularization, invalid data and numerical derivatives.

## Practice

Log the best competing gain at each node. Then optimize one dense feature using sorted prefix sums. Preserve ties and compare every chosen split with the original version.

[Course guide](../../README.md) · [Next lesson](../21_Scikit_Learn_API/README.md)
