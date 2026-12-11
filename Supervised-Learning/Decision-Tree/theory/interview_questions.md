# Decision Tree Interview Preparation

## Basic and Mathematical Questions

1. **What does a Decision Tree learn?** A hierarchy of feature tests partitioning the input space; leaf distributions or constants determine predictions.
2. **Classification versus regression?** Classification minimizes class impurity and predicts labels/proportions. Regression minimizes numerical target dispersion and predicts means or medians depending on criterion.
3. **What are entropy and information gain?** Entropy measures node uncertainty; information gain is parent entropy minus size-weighted child entropy.
4. **Why weight child impurities?** Children may contain unequal numbers of observations. A small pure child should not dominate a large mixed child.
5. **Derive Gini.** Sum the mismatch probabilities p(c)(1−p(c)) over classes, giving 1−Σp(c)².
6. **Why not always classification error?** It can remain flat while class proportions improve; Gini/entropy are more responsive split criteria.
7. **Which threshold candidates are sufficient?** Midpoints between sorted distinct numeric values represent the possible training partitions, subject to finite-precision handling.
8. **Why greedy?** Exhaustively searching complete tree structures is impractical; choosing a locally good split is efficient but not globally optimal.
9. **Why do trees overfit?** Small leaves can isolate noise and rare samples, giving unstable boundaries.
10. **Pre-pruning versus post-pruning?** Pre-pruning constrains growth; post-pruning removes branches after growing a larger tree.
11. **What does `ccp_alpha` penalize?** The number of leaves in R(T)+α|L|. Higher values favor simpler trees.
12. **Why no standardization?** Threshold-based partitioning generally depends on ordering, not feature distance or gradient conditioning. Preprocessing may still be needed for missing/categorical values.
13. **Does a tree extrapolate?** A regression tree routes unseen extremes to existing leaves and predicts their constants, rather than extending a trend.
14. **Are feature importances causal?** No. Impurity importance reflects training split usage and has biases; permutation importance measures performance sensitivity to shuffling under the evaluation distribution.
15. **Is a pure leaf certain?** No. A small pure training leaf can give an unjustifiably extreme probability on future data.
16. **Prediction complexity?** O(depth) tree comparisons, plus preprocessing. Balanced depth may be logarithmic in leaf count; pathological depth can be linear in sample count.

## Numerical Interview Questions

- **Counts [3,1]: entropy and Gini?** Approximately 0.811278 bits and 0.375.
- **Balanced 8-row parent split into (3,1)/(1,3)?** Information gain≈0.188722; Gini reduction=0.125.
- **Targets [1,2,3,8,9,10], split after 3?** Means 2/9; parent variance≈12.916667; weighted child variance≈0.666667; reduction=12.25.
- **A 10-row node inside a 100-row dataset gains 0.2 locally?** Global impurity decrease=0.02.
- **Four-leaf subtree R(T)=0.1 and root-leaf R(t)=0.4?** Weakest-link alpha=(0.4−0.1)/(4−1)=0.1.

Show arithmetic using [the worked guide](worked_examples.md), not only memorized answers.

## Scenario Questions

**100% train accuracy, 70% validation accuracy:** inspect data leakage first, then tune depth/leaf size/pruning on appropriate folds. Check stability across splits and data quality. More depth is unlikely to solve a variance problem.

**A model always predicts the majority class:** inspect class counts, confusion matrix and minority recall. Evaluate class weights, alternative thresholds and fold-local resampling; don't judge only accuracy.

**A categorical value appears only in production:** use an explicit unknown policy such as one-hot all-zero fallback, log its rate and validate resulting behavior. Don't silently refit the encoder during inference.

**Tree ranks customer ID first:** high-cardinality identifiers can overfit and inflate impurity importance. Investigate leakage, evaluate on entity-separated data, and consider whether the feature should exist at prediction time.

**Two nearly identical training sets produce different trees:** greedy early splits amplify small differences. Fix random seeds for reproducibility, compare bootstraps, regularize and consider ensembles for reduced variance.

**Performance falls but numeric means don't move:** mean-shift monitoring misses variance, category mix, feature relationships and concept drift. Check labeled performance and more detailed distribution/subgroup analyses.

**A user asks why a prediction occurred:** present the actual decision path and leaf evidence in original-domain terms where possible. Distinguish a model explanation from a causal or policy justification.

## Algorithm Comparisons

| Algorithm | Contrast with a single Decision Tree |
| :--- | :--- |
| Logistic Regression | Global linear log-odds boundary; often stable and compact, but nonlinear interactions require representation changes |
| KNN | Stores examples and predicts by distance; scaling matters and inference can be expensive; no explicit learned rule hierarchy |
| Random Forest | Averages randomized trees to reduce variance; larger models and less direct global interpretability |
| SVM | Optimizes a margin; kernels can express nonlinear boundaries; scaling and regularization choices matter |
| Naive Bayes | Uses conditional-independence assumptions to combine class/feature likelihoods; often compact and fast |
| Decision Tree | Axis-aligned partitions, direct local rules, little scaling need, but greedy instability and overfitting risks |

Compare on the same splits, target metric, feature availability and operational constraints; no universal winner exists.

## Coding Exercises and Answer Hints

1. **Entropy with zero-count classes.** Compute probabilities from positive counts, then −Σp log₂p; test pure, balanced and multiclass targets.
2. **Best numeric split.** Enumerate feature midpoints; reject undersized children; compute weighted gain; retain the best candidate and recurse.
3. **Leaf predictions.** Use majority class with a deterministic tie rule, mean for squared loss and median for absolute loss.
4. **Traversal.** Implement a loop from root to leaf with a documented `<=` branch policy. Test threshold equality explicitly.
5. **Stop conditions.** Check purity, depth, minimum split/leaf counts and weighted impurity decrease. Include constant-feature conflicting-label data.
6. **Improve speed.** Sort once per feature at a node and scan cumulative class counts or target sums rather than recomputing every child's statistics.
7. **Explain a prediction.** Apply the fitted preprocessing, follow the tree's numeric precision and record each node condition; compare final leaf IDs with estimator `apply`.
8. **Pruning exercise.** Calculate effective alpha for each eligible subtree, prune the weakest link, then recompute on the new tree. Use sklearn's pruning path as a reference for the library workflow; scratch code here does not implement post-pruning.

Reference implementations and tests are in `from-scratch/decision_tree.py` and `production/tests/`.

## MCQs with Answers

1. Gini of a pure node: A) 0 B) 0.5 C) 1. **A**: one class has probability 1.
2. Entropy of a balanced binary node: A) 0 B) 1 bit C) 2 bits. **B**.
3. Increasing `min_samples_leaf` generally: A) isolates more noise B) forces larger leaves C) adds features. **B**.
4. Increasing `ccp_alpha` generally: A) permits more leaves B) favors fewer leaves C) changes the target. **B**.
5. Squared-error regression leaf predicts: A) mode B) mean C) maximum. **B**.
6. Absolute-error regression leaf predicts: A) median B) maximum C) class count. **A**.
7. `feature_importances_` proves causation: A) true B) false. **B**.
8. `max_depth=1` allows at most: A) one leaf B) two leaves C) four leaves. **B**, for a binary tree.
9. Fit encoders before CV on all data: A) correct B) leakage risk. **B**.
10. ROC-AUC for a batch with only class 0: A) always 1 B) undefined C) equal to accuracy. **B**.

## Revision Notes

Count targets → compute impurity → weight child impurities → maximize gain → recurse → stop/prune → evaluate held-out data. Remember greedy is not globally optimal, scaling is usually unnecessary but encoding is not, pure leaves do not imply calibrated certainty, and feature importance does not imply causality.
