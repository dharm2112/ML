# SVM interview practice

Cover the answer after each question and solve it aloud. For coding prompts, write the code before reading the hint.

## Conceptual questions (30)

1. **Why maximize a margin?** It allows larger perturbations before a class change for the closest correctly separated points.
2. **What defines a hyperplane?** A nonzero normal and an intercept.
3. **Which way does w point?** Toward increasing score, perpendicular to the boundary.
4. **What does b change?** The location along the normal.
5. **What determines the sign convention?** The mapping between the two labels and signed targets.
6. **What is a support vector?** A training point with a nonzero dual coefficient.
7. **Can a margin point have zero coefficient?** Yes, redundant active constraints can have zero multipliers.
8. **Why use signed labels?** One inequality then represents both classes.
9. **When is hard margin infeasible?** When no separating hyperplane exists in the chosen space.
10. **Why introduce slack?** To allow violations at a controlled cost.
11. **Can a correct example incur loss?** Yes, if its signed score is below one.
12. **What does C control?** Violation cost relative to the weight penalty.
13. **What makes hinge loss convex?** It is the maximum of two affine functions of the score.
14. **Why use squared hinge?** It gives larger violations more influence and smooths the kink.
15. **How does logistic loss differ?** It decreases smoothly even beyond the unit margin.
16. **What does an RBF compare?** Squared distances through exponential decay.
17. **What is gamma?** An inverse squared length scale.
18. **What does polynomial degree control?** The order of feature interactions.
19. **What does coef0 affect?** Relative contributions of lower polynomial orders or the sigmoid offset.
20. **Why scale before fitting?** Units change distances and the implicit coefficient penalty.
21. **What does a Gram matrix contain?** Pairwise kernel evaluations.
22. **How does SVC learn multiclass decisions?** It trains one model per pair of classes.
23. **How does LinearSVC usually handle classes?** One decision against all remaining classes per label.
24. **Why can LinearSVC be faster?** It optimizes a linear model without general kernel evaluation.
25. **Is a decision score a probability?** No. Calibrate on held-out scores to estimate probabilities.
26. **What is SVR trying to fit?** A flat function with limited excess error beyond a tolerance.
27. **What is epsilon measured in?** Target units when the target is untransformed.
28. **When might logistic regression be preferable?** When compact linear log-odds estimates are central.
29. **Why compare a forest?** It handles interactions and is less sensitive to feature units.
30. **What does OneClassSVM learn?** A high-density acceptance region for reference examples.

## Mathematical questions (20)

1. **For w=(3,4), what is its norm?** 5.
2. **For b=−5 and x=(1,1), what is the score?** 3+4−5=2.
3. **What is that point’s signed distance?** 2/5=0.4.
4. **What is the full canonical width for this w?** 2/5=0.4.
5. **What happens to geometric margin if w and b double?** The numerator and denominator both double.
6. **For y=−1 and f=0.3, what is the hinge loss?** 1.3.
7. **For m=0.2, what is squared hinge?** 0.8²=0.64.
8. **For m=1, what is the hinge subdifferential in m?** The interval [−1,0].
9. **What is the gradient of half the squared weight norm?** w.
10. **What does an active example contribute before scaling?** −yx to the weight derivative and −y to the bias derivative.
11. **Why does the dual require yᵀα=0?** Stationarity in the unpenalized bias.
12. **Where does the upper bound C arise?** Slack stationarity gives α+μ=C with μ nonnegative.
13. **How do you recover b for a free support vector?** Subtract the kernel sum from its signed label.
14. **For signed examples at ±1, what is the hard-margin optimum?** w=1 and b=0 in one dimension.
15. **What is the corresponding common dual weight?** 0.5 for each point.
16. **How many pairwise classifiers for six classes?** 6×5/2=15.
17. **For distance 2 and gamma 0.25, what is RBF similarity?** exp(−1), about 0.368.
18. **How many entries does a 500-row training Gram matrix have?** 250,000.
19. **For residual −3 and epsilon 0.5, what is SVR loss?** 2.5.
20. **If TP=8, FP=2 and FN=4, what are precision and recall?** 0.8 and 8/12 respectively.

## Coding questions (20)

1. **Convert arbitrary binary labels to signed targets.** Sort unique labels and convert inverse indices using 2i−1.
2. **Vectorize a hyperplane score.** Compute X @ w + b.
3. **Implement hinge loss.** Use np.maximum(0, 1-y*scores).
4. **Find active examples.** Mask signed scores strictly below one for the chosen subgradient.
5. **Check gradients numerically.** Use centered differences away from hinge kinks.
6. **Implement the bias update.** Subtract the step size times the active signed-label derivative.
7. **Draw a vertical boundary.** Use a contour of f=0 or a vertical line at −b/w₁.
8. **Highlight support vectors.** Index the training matrix with support_ and draw hollow circles.
9. **Implement a quadratic kernel.** Return (1 + X @ Z.T) ** 2.
10. **Check a sample Gram matrix.** Check symmetry and inspect eigvalsh with a small tolerance.
11. **Build an RBF grid search.** Tune svc__C and svc__gamma in a scaling pipeline.
12. **Compare scalers honestly.** Pass whole pipelines through identical CV folds.
13. **Encode unseen categories.** Fit OneHotEncoder with handle_unknown set to ignore inside the pipeline.
14. **Retrieve support counts.** Inspect the fitted SVC’s n_support_.
15. **Train a calibrated model.** Wrap the preprocessing pipeline in CalibratedClassifierCV.
16. **Plot a precision–recall curve.** Use held-out positive scores and matching binary labels.
17. **Tune a housing regressor.** Cross-validate C, epsilon and kernel on training rows using negative MAE.
18. **Test serialization.** Compare probabilities before and after loading a temporary artifact.
19. **Validate a schema.** Reject duplicates, compare names and restore saved order before inference.
20. **Time batch inference.** Warm up once and time a representative batch with perf_counter.

## Scenarios questions (15)

1. **Both train and validation accuracy are low. What next?** Check labels and units, then explore C and feature nonlinearity.
2. **Training is perfect but validation is weak. Why?** Inspect high gamma, excessive C and noisy points.
3. **Only the majority class is predicted. What do you inspect?** Per-class recall, weights, score direction and threshold.
4. **A new site reports different measurement units. What breaks?** Distance geometry changes. Convert units before the saved pipeline.
5. **A test fold has one class. How do you handle AUC?** Mark it undefined and revisit the split strategy.
6. **A customer appears in several folds. What changes?** Group the observations by customer.
7. **The model predicts future demand. How do you split?** Use time-ordered validation and features available at forecast time.
8. **An unknown category appears. What should happen?** Apply the saved fallback and record its occurrence.
9. **Prediction is slow for one row. Where do you look?** Separate loading and preprocessing from support-vector evaluation.
10. **A million sparse documents arrive. Which baseline first?** Try a sparse linear classifier with appropriate text features.
11. **An extreme point changes the boundary. What do you do?** Check its validity and compare robust preprocessing and smaller C.
12. **AUC rises while threshold accuracy falls. How is that possible?** Ranking improved while the operating point changed.
13. **Housing errors are small on twenty cases. Can you generalize?** Quantify split uncertainty and test on representative new data.
14. **Anomaly flags spike after a sensor change. What first?** Check units, missingness and the reference distribution.
15. **The model’s columns arrive reordered. How do you respond?** Validate names and restore the stored order.

## Advanced questions (15)

1. **Why does a PSD Gram matrix matter?** It preserves convexity of the standard dual minimization form.
2. **Does one PSD sample prove a valid kernel?** No. Validity must hold for every finite sample.
3. **Why can sigmoid kernels be risky?** Some parameter and input combinations give indefinite Gram matrices.
4. **How does the dual enable kernels?** Training and scoring involve only feature-space inner products.
5. **What if no coefficient lies strictly between zero and C?** Use KKT bounds on the intercept.
6. **How does class weighting alter the dual?** It changes example-specific upper bounds.
7. **Can an alpha at C belong to a correct point?** Yes, for example a correctly classified margin violation.
8. **What makes a nu setting infeasible?** The requested class-balanced dual mass can exceed available minority capacity.
9. **How does Nyström save work?** Approximate similarities through a small landmark set.
10. **What do random Fourier features approximate?** A translation-invariant kernel using randomized sinusoidal features.
11. **How does RBF prediction behave far away?** Similarities vanish and the score approaches the intercept.
12. **Why can OvR-shaped output mislead?** SVC can transform pairwise scores into one column per class.
13. **How do correlated features complicate permutation importance?** One can substitute for another when shuffled.
14. **How would you support several regression targets?** Use separate estimators with a multi-output wrapper and evaluate each target.
15. **When is nested CV useful?** When estimating the performance of a tuning procedure without a separate untouched test set.
