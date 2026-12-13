# Scikit-learn SVM lab

From SVM run `python sklearn/svm_demo.py` for Iris and `python examples/projects.py` for binary classification and regression. Run `python examples/advanced.py` for kernel approximation, preprocessing and anomaly detection.

| Estimator | Use | Controls |
|---|---|---|
| SVC | Pairwise multiclass kernel classification | C, kernel, gamma, degree, coef0, class_weight |
| LinearSVC | Fast linear classification, usually one-vs-rest | C, loss, dual, tol, max_iter |
| NuSVC | Kernel classification with feasible margin-error and support bounds | nu, kernel, gamma |
| SVR | Epsilon-insensitive regression | C, epsilon, kernel, gamma |
| LinearSVR | Specialized linear regression | C, epsilon, loss, dual |
| NuSVR | Learns a tube width through a ν trade-off | C, nu, kernel |
| OneClassSVM | Novelty detection from normal examples | nu, kernel, gamma |

`fit` learns parameters and `predict` produces labels or values. Classifier `score` gives accuracy and regression `score` gives R². A search object's score follows its configured scorer. Binary `decision_function` orders samples by signed score. Its magnitude needs normalization for geometric distance. Multiclass scores depend on the strategy.

For fitted SVC, `support_` gives positions in the fitted array, `support_vectors_` contains transformed rows for ordinary built-in kernels, and `n_support_` counts them per class. `dual_coef_` contains signed dual coefficients in binary SVC. `intercept_` stores b. LinearSVC exposes coefficients without an explicit support-vector list. Its default squared hinge, intercept treatment and multiclass solver can differ from linear-kernel SVC.

`gamma="scale"` uses the reciprocal of feature count times training variance for nonconstant data. `auto` uses reciprocal feature count. Gamma has no effect on a linear kernel. Degree applies to polynomial kernels. Offset applies to polynomial and sigmoid. Increasing cache_size can reduce repeated kernel calculations within a memory budget. Set tol for solver precision and investigate warnings before raising max_iter. The [production lab](../production/README.md) uses fold-based probability calibration and persists the whole model.
