# Support Vector Machines in 21 lessons

Use the [worked derivations](worked_examples.md) beside lessons 2–12. Each lesson ends with a task. Before running code, predict what should happen and write down what would disprove your prediction.

## 1 Introduction

Imagine sorting flowers using petal length and width. Several lines can separate two groups perfectly. A support vector machine (SVM) asks which line leaves the most room on both sides. The nearest constraints determine how far it can move. The maximum-margin ideas developed in statistical learning theory led to the soft-margin support-vector networks of Cortes and Vapnik in 1995.

Classification learns a boundary from labeled examples. Regression fits a function with an error tolerance. One-class SVM learns a region typical of reference observations. Linear models work well as text classification baselines with many sparse features. A kernel SVM can learn curved boundaries on moderate datasets. Large training sets, poorly scaled measurements and strict probability requirements deserve special care.

| Model | What it learns | When to compare it |
|---|---|---|
| Logistic regression | Linear log odds via log loss | Probabilities and a compact baseline |
| Decision tree | A hierarchy of coordinate thresholds | Readable rules and nonlinear interactions |
| Random forest | Averaged randomized trees | Tabular interactions and lower sensitivity to units |
| Linear SVM | A regularized margin | Sparse or high-dimensional features |
| Kernel SVM | A margin in a transformed space | Curved structure and manageable sample counts |

**Practice** Draw two possible separating lines on the [margin figure](../outputs/visualizations/margin.png). Explain which one tolerates a larger perturbation.

## 2 Hyperplanes

For d features, $f(x)=w^Tx+b$ is a scalar score. Its zero set has dimension d−1 when $w\ne0$. In two dimensions solve for $x_2=-(w_1x_1+b)/w_2$ when $w_2\ne0$. If $w_2=0$, the boundary is vertical. A displacement u along the surface satisfies $w^Tu=0$, so w is normal to it. Increasing b moves the surface opposite w. Our binary code assigns a zero score to the second sorted label.

**Practice** Run [geometry.py](../examples/geometry.py). For $w=(3,4), b=-5$ find the score at (1,1) before checking the output.

## 3 Support vectors and margins

The signed Euclidean distance is $f(x)/\|w\|$. With labels ±1, the functional margin $m_i=y_i f(x_i)$ is positive for a correct prediction away from zero. Dividing by $\|w\|$ gives geometric margin. Rescaling w and b together by a positive number leaves geometry unchanged. Normalize the closest hard-margin examples to $m_i=1$. The two supporting planes $f=\pm1$ are $2/\|w\|$ apart.

In the dual, support vectors carry positive coefficients. An example lying exactly on a margin may have zero coefficient in a degenerate solution. Moving an inactive point while preserving feasibility can leave the solution unchanged. Moving an active constraint can rotate the boundary.

**Practice** Compare the circled points in the two panels. Explain why a primal margin candidate and a nonzero dual coefficient are different tests.

## 4 Hard margin

For separable data minimize $\|w\|^2/2$ subject to $m_i\ge1$. This convex quadratic objective and affine constraints make every local optimum global. An extreme observation near the other class can severely narrow the margin. Identical inputs with opposite labels would require both $f\ge1$ and $f\le-1$. No hard-margin solution exists in that representation.

**Practice** Solve the two-point problem in the worked guide. Add the opposite label at the same location and write down the contradictory constraints.

## 5 Soft margin

Allow slack $\xi_i\ge0$ with $m_i\ge1-\xi_i$ and add $C\sum_i\xi_i$ to the objective. At the minimum $\xi_i=\max(0,1-m_i)$. Slack between zero and one means a correct point inside the margin, one means a boundary point, and above one means a wrong-side point. Small C favors smaller weights even if more points violate the margin. High C gives violations more influence and can fit noise. Realized widths also depend on scaling and the kernel.

**Practice** Compare rows in the [C and gamma grid](../outputs/visualizations/c_gamma.png) while holding the column fixed. Find a boundary that follows individual noisy observations.

## 6 Loss functions

Zero-one loss counts errors and is discontinuous. Hinge loss upper-bounds the error indicator with a piecewise linear penalty. Squared hinge increases the influence of large violations. Logistic loss $\log(1+e^{-m})$ is smooth and remains positive for finite margins. Hinge becomes exactly zero at one. At that kink either limiting derivative or any value between them is a valid subgradient. The scratch code chooses zero for the loss term there. The regularizer still contributes.

**Practice** Plot or inspect [the four losses](../outputs/visualizations/losses.png). Calculate each for margins −1, 0, 0.5 and 2. Check the tie convention.

## 7 Optimization

The primal chooses weights, bias and slack. A Lagrange multiplier prices violation of a constraint. Minimizing the Lagrangian over primal variables gives a lower bound for each dual-feasible multiplier vector. Maximizing that bound gives the dual. The soft-margin problem has strictly feasible slack choices, enabling strong duality. For a positive semidefinite kernel, the dual is a concave quadratic maximization with box bounds and one equality. KKT conditions connect feasibility, stationarity and complementary slackness. See [the complete elimination and numerical solution](worked_examples.md#dual-and-kkt).

Gradient descent follows a differentiable objective downhill. Subgradient steps also handle a hinge kink but individual iterations can increase loss. A nonlinear input boundary can still arise from convex optimization in feature space. An indefinite similarity can lose this guarantee.

**Practice** Recover b from a free support vector. Explain why an observation with coefficient C need not be misclassified.

## 8 Kernel trick

A circle cannot generally be separated from a surrounding ring by a line. Add squared radius $r^2=x_1^2+x_2^2$ and a threshold in that feature becomes a circle in the original coordinates. The dual uses observations only through inner products. A kernel evaluates $\phi(x)^T\phi(z)$ without explicitly constructing every mapped coordinate. A Gram matrix has entries $K_{ij}=K(x_i,x_j)$. Symmetry and positive semidefiniteness for every finite sample characterize a real inner-product kernel.

**Practice** Inspect the [radial map](../outputs/visualizations/mapping.png). Change the radius threshold and count which examples switch sides. Verify the two Gram eigenvalues in the geometry demo.

## 9 Kernel families

| Kernel | Formula | Interpretation |
|---|---|---|
| Linear | $x^Tz$ | Global linear score |
| Polynomial | $(\gamma x^Tz+r)^d$ | Interactions up to degree d with nonzero offset |
| RBF | $\exp(-\gamma\|x-z\|^2)$ | Similarity decays with distance |
| Sigmoid | $\tanh(\gamma x^Tz+r)$ | Saturates and may be indefinite |
| Custom example | $(1+x^Tz)^2$ | An explicit polynomial feature map exists |

Here r is `coef0`. Nonnegative gamma and offset and positive integer degree give the usual PSD polynomial construction. Large powers may overflow. A callable receives two matrices and must return an $n_X\times n_Z$ matrix. A precomputed test kernel must compare test rows with training rows in fitted order. A positive eigenvalue check on one sample cannot prove validity for every input.

**Practice** Compare [the four boundaries](../outputs/visualizations/kernels.png) with the fold scores in [advanced.py](../examples/advanced.py). Explain why appearance alone cannot establish a winner.

## 10 C and gamma

For an RBF, distance $1/\sqrt{\gamma}$ gives similarity $e^{-1}$. Small gamma makes influence broad. Large gamma gives each point a narrow neighborhood. Large C with high gamma can create small isolated regions. Small C with low gamma can wash out structure. Search logarithmically after scaling. Grid search checks each declared combination. Randomized search samples a limited number of candidates. Use identical validation folds and keep the test labels out of parameter selection.

**Practice** Compare the nine plotted combinations. Inspect the selected settings in [training metadata](../production/models/svc-wisconsin-v1.json). Expand one edge of the grid only if training-fold evidence warrants it.

## 11 Classification

Binary SVC predicts from a signed score. For k classes SVC fits $k(k-1)/2$ one-vs-one models. Its default one-vs-rest-shaped scores are transformed pairwise results. LinearSVC ordinarily fits one classifier per class versus the rest. NuSVC uses a feasible ν to bound training margin errors from above and support-vector fraction from below under the usual assumptions. Highly uneven class counts can make ν infeasible.

A score is useful for ranking. To estimate probabilities, the production example fits sigmoid calibration on held-out folds. Calibration changes the interpretation and may change threshold decisions. Balanced class weights increase the effective C of underrepresented examples. Evaluate minority precision and recall explicitly.

**Practice** Run [the Iris comparison](../sklearn/svm_demo.py). For four classes predict the dimensions of OvO and OvR scores, then check with a four-class synthetic dataset.

## 12 Support vector regression

An SVR fits a flat function while tolerating errors of at most ε. The loss is $\max(0,|y-f(x)|-\epsilon)$. Observations strictly inside the tube have zero dual contribution. Points on or outside it can support the fit. Two slacks penalize deviations in opposite directions. Larger ε often reduces support count. Larger C penalizes excess residuals more. NuSVR uses ν to trade tube width against errors. LinearSVR is a specialized linear solver. RBF SVR can bend around structure and tends toward its intercept far from the training points.

**Practice** Inspect the [tube](../outputs/visualizations/svr.png). For actual 12, prediction 10 and ε=0.5, calculate the excess error. Compare the four housing fits using MAE.

## 13 Preprocessing

Changing one coordinate from meters to centimeters multiplies its squared-distance term by 10,000. It also changes the penalty on an equivalent linear coefficient. StandardScaler uses training means and standard deviations, MinMaxScaler uses extrema, and RobustScaler uses medians and interquartile ranges. Outliers can still influence hinge loss after robust scaling. Investigate errors and compare C values before discarding rows.

Split first. Within every fold fit median imputation and numeric scaling, categorical imputation and one-hot encoding, then optional feature selection or PCA and the estimator. PCA preserves high-variance directions which may omit predictive signals. Keep sparse matrices sparse by avoiding centering where required.

**Practice** Run the mixed-field and PCA examples. Change the synthetic site field to an unseen category at inference and explain the all-zero encoded block.

## 14 NumPy implementation

Follow [the scratch guide](../from-scratch/README.md) through signed label conversion, hinge loss, regularization, subgradients, predictions and margin candidates. The seed-42 noisy example reserves 50 rows and fits its scale on 150 training examples. A kernelized implementation would instead maintain dual coefficients, enforce their constraints and evaluate similarities to support vectors.

**Practice** Compare the best objective and held-out accuracy for two learning rates. Explain why a lower training loss can coexist with lower test accuracy.

## 15 Scikit-learn

Use [the API reference](../sklearn/README.md) to inspect trained estimators and explain all support-vector attributes. The grid search, randomized search, persistence and calibrated inference are separate runnable examples.

**Practice** Recover three original support rows with `X[svc.support_[:3]]`. Transform them with the fitted scaler and compare with `support_vectors_`.

## 16 Evaluation

Confusion matrices use actual rows and predicted columns. Accuracy is the correct fraction. Precision is TP/(TP+FP), recall is TP/(TP+FN) and F1 is their harmonic mean. Macro averaging weights classes equally. ROC plots recall against false-positive rate across thresholds. ROC-AUC measures ranking. Precision–recall plots reveal the precision cost of higher recall, especially for rare positives. Average precision weights precision by recall increments.

MAE averages absolute errors, MSE averages squared errors, and RMSE restores target units. $R^2=1-\text{SSE}/\text{SST}$ can be negative and its raw formula needs nonconstant targets. Use stratified folds for independent classification rows, K-fold for independent regression rows, grouped or temporal splits for dependent records. Compare identical splits. Timing a grid search includes repeated fitting, so its runtime is not a single-model speed comparison.

**Practice** Derive precision and recall from [the saved matrix](../outputs/metrics.json). Inspect the [ROC and PR curves](../outputs/visualizations/evaluation.png) and identify what a threshold change could affect.

## 17 Advanced methods

Random Fourier features approximate the RBF with cosines of random projections. For $\omega\sim N(0,2\gamma I)$ the expectation of $\cos(\omega^T(x-z))$ is the RBF. Nyström uses m landmark rows and approximates the Gram matrix by $K_{nm}K_{mm}^{\dagger}K_{mn}$. Both supply explicit features for a linear solver. Fit the map inside each fold.

OneClassSVM learns normality from reference examples and emits +1 for inliers or −1 for unusual points. ν does not guarantee a future rejection rate. For sample-specific penalties use sample weights. A nonlinear SVM has no single original-feature coefficient vector. Permutation importance on held-out data can help, though correlated features complicate it. Multiple regression targets usually require separate fits such as MultiOutputRegressor.

Dense Gram storage costs $8n^2$ bytes in float64. Solvers can cache part of it. Kernel SVC fitting often scales at least quadratically in rows and can approach cubic work. A dense binary RBF prediction costs roughly O(sd) for s support vectors and d features. A linear score costs O(d). Approximation trades exact kernel evaluation for map construction and model size.

**Practice** Compare both approximations with exact RBF in the advanced script. Count false rejections on unseen normal observations.

## 18 Troubleshooting

| Symptom | Check | Experiment |
|---|---|---|
| Both training and validation weak | Scale, label coding, too much regularization | Increase C or try a moderate RBF gamma |
| High training score, poor validation | Noise, leakage, excessive flexibility | Lower C or gamma and inspect fold variability |
| One class dominates | Counts, score direction and cost | Stratify, compare weights and validate thresholds |
| Slow fitting or memory pressure | n, kernel cache, number of fits | LinearSVC, smaller search or approximate features |
| Unstable convergence | Units, extreme values, iteration limit | Scale, check outliers, then raise the limit |
| Implausibly high test score | Duplicates, entity overlap, target leakage | Group split or time split and refit preprocessing |
| Deployment scores changed | Column order, version, drift | Replay saved inputs and training transformations |

**Practice** Deliberately multiply one Iris column by 100. Compare validation with and without the scaler. Explain why optimizing on test performance would bias the comparison.

## 19 Projects

[Iris](../sklearn/svm_demo.py) explores feature means, class names and four classifiers. The two-feature figure uses petal measurements for visibility while evaluation uses four features. [The comparison script](../examples/projects.py) fits SVM and three baselines on one Breast Cancer split, then tunes four housing regressors. Read [data meanings](../datasets/README.md) before interpreting results.

**Practice** Compare housing MAE in lakhs and R². Explain why the test set of twenty homes limits confidence in small score differences.

## 20 Production

Follow [the workflow](../production/README.md) to train, save, evaluate and reload. The monitored batch includes input shifts and performance when labels arrive. The API section outlines a deployment contract.

**Practice** Reorder columns and reproduce the predictions. Remove one column and observe the validation error. Inject a mean shift and inspect the review list.

## 21 Interview preparation

Use the [100-question bank](interview_questions.md). Explain the two-point dual without looking at the solution, implement one coding prompt and justify your choice of metric in a scenario.

**Practice** Give a two-minute explanation of how the kernel trick follows from the dual and why support-vector count matters at prediction time.
