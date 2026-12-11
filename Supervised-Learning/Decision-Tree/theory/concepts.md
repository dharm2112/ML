# Decision Trees: Complete Concept Guide

## 1. Introduction

A tree predicts by asking questions such as “petal length ≤ 2.45 cm?” and following the corresponding branch. It is called tree-based because the learned rules form a rooted hierarchy. Training examples supply labels for classification or numeric targets for regression. The algorithm recursively partitions feature space; its leaves summarize the targets in each region.

Applications include interpretable baseline classification, customer segmentation, equipment-failure prediction and local price estimation. Trees capture interactions and nonlinear patterns without manually constructing polynomial terms. Small trees are easy to inspect, numeric features generally need no scaling, and classification and regression share the same structure.

Limitations include overfitting, unstable splits, axis-aligned boundaries, biased impurity importance and unreliable extreme leaf probabilities. A linear model learns a global weighted sum; a tree learns local regions with constant predictions. Trees can approximate nonlinear functions, but may need many regions to represent a simple diagonal boundary that a linear model expresses compactly.

## 2. Tree Structure

- **Root:** the initial node containing all training rows; depth is zero.
- **Internal/decision node:** tests a feature condition and routes rows to children.
- **Branch/edge:** connects a parent to a child and represents a test outcome.
- **Leaf/terminal node:** stores a class distribution or regression prediction; no further split.
- **Parent/child:** relative positions in the hierarchy; every non-root node has one parent.
- **Depth:** number of edges from the root. Tree depth is the deepest leaf's depth.

For prediction, start at the root, evaluate its rule, follow the selected child, and repeat until a leaf. In our code `value <= threshold` goes left, otherwise right. A depth-zero tree has one leaf and predicts the same summary everywhere. A binary tree with L leaves has 2L−1 total nodes when every internal node has two children. Stops depend on purity, sample counts, depth, achievable gain and optional pruning.

`from-scratch/decision_tree.py` prints an ASCII tree. `sklearn/decision_tree.py` exports readable rules. The full fitted depth-three Iris tree is shown in `outputs/visualizations/iris_tree.png`; the plot is not a truncated view of a deeper tree.

## 3. How Decisions Are Made

For a numeric feature, sort the distinct values and consider thresholds between adjacent values. Every candidate creates a left region $x_j\le t$ and right region $x_j>t$. Compute parent impurity and weighted child impurities. Among allowed candidates and features, choose the largest reduction, then repeat separately in each child.

This is **greedy recursive partitioning**: optimize the immediate split rather than searching all possible complete trees. Greedy search is tractable but does not guarantee the best final tree. A feature with weak marginal value may become useful after another split. XOR illustrates a failure: both first splits can have zero gain although two levels can classify perfectly. Our scratch implementation stops at zero gain; it therefore intentionally cannot discover that XOR solution.

**Binary versus multiway:** CART-style trees use binary splits. Other families, such as classical categorical ID3, can create one branch per category. C4.5 uses gain ratio to adjust for split information. Those are different algorithms, not interchangeable names for scikit-learn's implementation.

**Categorical features:** nominal categories have no natural numeric ordering. Integer codes can impose an arbitrary order and misleading thresholds. One-hot encode nominal categories; an explicitly ordered encoding can suit ordinal values such as low/medium/high. Scikit-learn's DecisionTree estimators take numeric features, so our mixed-data pipeline performs encoding first. Tree boundaries are axis-aligned rectangles in two dimensions; compare depth-one, depth-four and unrestricted examples in the boundary plot.

## 4. Classification Impurity

A node is pure when all targets belong to one class. Let $p_c=n_c/n$ be the empirical proportion of class c. Common impurity measures are:

$$H=-\sum_c p_c\log_2p_c,\qquad G=1-\sum_c p_c^2,\qquad E=1-\max_c p_c.$$

**Entropy derivation:** an event with probability p carries surprisal $-\log_2p$ bits. Averaging surprisal over class probabilities gives entropy. Independent-event surprisal adds because logs turn products into sums. Define $0\log 0=0$ by its limiting value. Entropy is zero for a pure node, and reaches $\log_2 C$ for C equally likely classes.

**Gini derivation:** if a label is drawn randomly from the node's class distribution, its expected mismatch probability against another independent label from that distribution is $\sum_c p_c(1-p_c)=1-\sum_c p_c^2$. This is not the same as misclassification by a majority-vote prediction. Gini is zero at purity and has maximum $1-1/C$.

**Classification error:** predicting the majority class makes errors on fraction $1-\max p_c$. It is useful for interpreting leaf mistakes but often less sensitive than entropy/Gini to changes in class proportions; standard sklearn classification criteria use Gini or entropy/log loss instead.

For a balanced binary node, entropy=1 bit, Gini=0.5, error=0.5. For proportions (0.75,0.25), entropy≈0.811278, Gini=0.375, error=0.25. The scales differ: don't compare a Gini reduction numerically to an entropy reduction as if their units matched.

## 5. Information Gain

Entropy describes uncertainty **within a node**; information gain describes the decrease in uncertainty **after a split**:

$$IG=H(P)-\sum_{k\in\text{children}}\frac{n_k}{n_P}H(k).$$

The weights matter: a tiny pure child must not count as much as a large mixed child. Calculate gain for every candidate threshold of every eligible feature and select the largest permitted gain.

For a parent with four class-0 and four class-1 rows, H(P)=1. Split into children with counts (3,1) and (1,3). Each entropy is 0.811278; weighted child entropy is 0.811278; information gain is 0.188722 bits. A second feature producing children (4,0) and (0,4) has gain 1 and wins, if those splits are otherwise allowed. Worked examples also compare unequal child sizes and competing features.

High-cardinality features offer many candidate splits and may overfit. Classical multiway information gain can favor features with many distinct categories; ID-like features are a warning sign. Encoding and regularization do not automatically make identifiers meaningful.

## 6. Gini-Based Splitting

Use the same weighted formula with Gini instead of entropy:

$$\Delta G=G(P)-\frac{n_L}{n_P}G(L)-\frac{n_R}{n_P}G(R).$$

For the balanced parent above, G(P)=0.5. Children (3,1) and (1,3) have G=0.375, so reduction=0.125. Pure children yield reduction=0.5. This often selects similar splits to entropy, but the rankings can differ. Gini avoids logarithms; the speed difference is usually less important than dataset size and search complexity.

Use either criterion as a sensible starting point and compare on training-only CV. There is no rule that entropy always produces better trees. `examples/practical_projects.py` reports Gini versus entropy on identical folds. Compare each criterion's validation metric rather than comparing their raw impurity values.

## 7. Regression Trees

Regression leaves predict numbers, and splits seek homogeneous numeric targets rather than class distributions. Squared-error node impurity is population variance:

$$I_{MSE}(S)=\frac1{|S|}\sum_{i\in S}(y_i-\bar y_S)^2.$$

The split criterion is parent variance minus size-weighted child variances. For absolute error, the node center is a median and impurity is mean absolute deviation from that median. Thus sklearn `squared_error` leaves predict means and `absolute_error` leaves predict medians.

For targets [1,2,3,8,9,10], parent mean=5.5 and variance=77.5/6≈12.916667. Splitting after 3 produces means 2 and 9, each child variance=2/3; reduction=12.25. For targets [1,2,100], a mean leaf predicts 34.333 while a median leaf predicts 2. The median is less sensitive to that target outlier.

Regression predictions are piecewise constant. Trees do not extrapolate a trend outside the observed feature range; new extremes follow an existing path. Mean/median leaf predictions remain within the leaf's training target range. Classification uses class probabilities/voting; regression uses local numerical summaries. The same partitioning machinery underlies both.

## 8. Growth and Stopping

| Control | Meaning | Effect |
| :--- | :--- | :--- |
| `max_depth` | Maximum root-to-leaf edge count | Limits interactions and path length |
| `min_samples_split` | Minimum rows required to consider splitting a node | Does not by itself guarantee large children |
| `min_samples_leaf` | Minimum rows in **each** child | Prevents tiny leaves and smooths predictions |
| `max_leaf_nodes` | Maximum leaves, grown best-first in sklearn | Directly bounds region count |
| `min_impurity_decrease` | Minimum globally weighted decrease | Rejects weak splits |
| Purity/no valid candidate | All targets identical or no eligible split | Stops even with no depth bound |

For total training count N, node count $n_t$, local gain $\Delta I$, sklearn's impurity-decrease gate uses $(n_t/N)\Delta I$ (with weighted counts when sample weights apply). Our scratch implementation uses that same unweighted global factor. Do not confuse it with a threshold on local gain alone.

Pre-pruning means stopping growth using such conditions. Fully grown trees can memorize training labels, including noise, unless duplicates with conflicting targets prevent pure leaves. More restrictive settings can underfit; less restrictive settings can overfit. Tune them on validation folds. The scratch model implements depth, sample split/leaf and impurity-decrease controls; leaf-count budgets and post-pruning are demonstrated with sklearn.

## 9. Overfitting and Underfitting

An unrestricted tree can split on accidental detail, achieving very high training accuracy and weaker validation accuracy: low training bias, high variance. A stump may miss meaningful interactions, giving poor scores on both training and validation: high bias. Tree depth alone is not a complete measure of quality; leaf size, data quality and effective sample count matter too.

The depth-comparison plot shows training and cross-validation accuracy as maximum depth increases. The **learning curve** instead varies the number of training rows while holding model settings fixed. A persistent gap can indicate variance; similarly low training/validation scores can indicate bias or weak features. These are diagnostic patterns, not proofs.

Control overfitting with sample/leaf limits, pruning, better data and proper validation. Compare trees using the same split policy. For customers observed repeatedly, use entity-grouped folds; for future prediction, use chronological splits. Randomly splitting related records may leak information.

## 10. Pruning

**Pre-pruning** stops growth early. It is cheap but may block a split whose deeper descendants would help. **Post-pruning** starts with a larger tree and removes branches that do not justify their complexity.

Cost-complexity pruning minimizes:

$$R_\alpha(T)=R(T)+\alpha|L(T)|,$$

where $R(T)=\sum_{l\in L(T)}(n_l/N)I(l)$ is total sample-weighted leaf impurity and $|L(T)|$ is the number of terminal leaves. Larger alpha penalizes each extra leaf more strongly; alpha zero imposes no added complexity penalty. Classification misclassification cost is another textbook formulation; sklearn's implementation uses the selected impurity.

**Weakest-link pruning:** for a subtree rooted at t, define

$$\alpha_{eff}(t)=\frac{R(t)-R(T_t)}{|L(T_t)|-1}.$$

This is the impurity increase per removed leaf if that subtree becomes a single leaf. Prune the smallest effective-alpha branch(es), recompute candidates and repeat. This produces a nested sequence up to the root-only tree. `cost_complexity_pruning_path` returns effective alphas and total leaf impurities.

**Selection:** keep the test split untouched. Our pruning script displays a path calculated on training rows, then selects `ccp_alpha` using a predeclared grid and training-only CV. Using the entire training set's labels to construct candidate alphas before CV can slightly couple candidate generation to validation folds; a fixed grid avoids that issue, or derive candidates inside nested training folds. The pruning plot uses a dedicated illustrative validation split and does not choose production parameters.

## 11. Handling Data

**Numerical:** thresholds compare values directly. Scaling is usually unnecessary because an order-preserving affine transformation preserves candidate partitions; finite precision and prediction thresholds near gaps can still affect details. Arbitrary nonlinear monotonic transforms preserve training ordering but midpoint interpolation can change the boundary for new values.

**Binary:** represent meaningful flags as 0/1. **Ordinal:** encode real order explicitly, e.g. low=0, medium=1, high=2. **Nominal categorical:** one-hot encoding avoids inventing an order, at the cost of more columns. Our pipeline imputes missing numeric values with training medians and categorical missingness with `__missing__`, then one-hot encodes nominal features. Unseen categories map to an all-zero vector for that categorical block through `handle_unknown='ignore'`; that is a fallback representation, not a learned new category.

**Missingness:** sklearn support for native missing-value routing depends on estimator/options/version. This module uses explicit preprocessing for consistent behavior. Fit imputers/encoders only on training folds. Entirely empty numeric training columns need a policy: our imputer retains them with zero, but real workflows should review whether to drop or repair them. Schema checks reject entirely missing input rows.

**Outliers:** numeric thresholding is generally less sensitive to feature magnitude than distance-based models, but extreme target values influence squared-error regression means, and trees may isolate unusual points. Median-based regression and larger leaves can help; they are not universal outlier protection.

**Imbalance:** a tree can achieve high accuracy by favoring the majority class. Use stratified folds, per-class recall, macro F1, confusion matrices and appropriate threshold selection. `class_weight='balanced'` weights classes inversely to frequency; it affects splits and leaf probability proportions. It does not guarantee improvement, as the advanced example lets you check. Resampling must happen within training folds.

## 12. Advanced Concepts

**Impurity feature importance:** add each feature's globally weighted impurity reductions over its split nodes, then normalize the totals to sum to one (or all zero for a stump). This measures training split usage, not causal influence. Many possible split points and high-cardinality features can receive inflated importance.

**Permutation importance:** freeze a fitted model, score it on held-out rows, shuffle one feature repeatedly, and measure the score drop. Report variability. Correlated features can substitute for each other, reducing measured importance; negative importance can arise from noise or harmful reliance. If you use results for feature selection, reserve fresh evaluation data or nest the selection. Our script treats holdout importances as explanations of a frozen model.

**Global versus local:** `plot_tree`, `export_text` and aggregate importance describe the model globally. A decision path explains which conditions a particular sample followed. The production `explain` function returns transformed feature names, values, operators, thresholds and a leaf ID; it is not a causal explanation.

**Probability estimation:** a classification leaf predicts empirical class proportions, or weighted proportions when weights are used. Pure leaves can yield probabilities 0 or 1 without strong evidence. Log loss exposes confidently wrong predictions. Larger leaves, pruning and separately validated calibration can help.

**Multi-output:** sklearn can predict multiple classification or regression targets with a shared tree. Split quality aggregates target criteria. Multi-output classification `predict_proba` returns one probability array per output, not a single 2D matrix. Targets with very different regression scales may dominate the aggregated criterion. The scratch implementation is intentionally single-output.

**Instability and greedy limitations:** small data changes can change the top split and the entire hierarchy. A fixed `random_state` makes the same experiment reproducible; it does not make the estimator statistically stable. The advanced script compares an original tree with a bootstrap-trained tree. Random forests reduce variance by aggregating randomized trees; they are a separate algorithm.

## 13. Mathematics and Complexity

The impurity and weighted-gain formulas appear in §4–7; pruning is in §10. The [worked numerical guide](worked_examples.md) derives each with arithmetic.

For squared-error leaf prediction a, differentiate $\sum_i(y_i-a)^2$: its derivative $2\sum_i(a-y_i)=0$ gives $a=\bar y$. Dividing by n yields variance as node impurity. For absolute error, moving a right changes the sum of absolute deviations by the number of observations to its left minus the number to its right; a median balances those counts. With an even sample count, any point between the middle observations minimizes absolute error; NumPy uses their average.

For n rows, d features, depth h and L leaves: inference follows one path, O(h) per sample; a balanced tree has h≈log₂L, while a pathological tree may approach O(n). A binary tree stores O(L) nodes plus output summaries (O(LC) for C class probabilities). Preprocessing and categorical expansion have additional costs.

Optimized CART training is often summarized as roughly O(d n log n) for balanced trees with efficient sorted split scanning; repeated sorting and imbalance can worsen it. That bound is not a promise for every implementation. Our readable scratch search recomputes child statistics for each candidate: roughly O(d m²) at a node with m rows before extra sorting/unique-label overhead; an unbalanced sequence can approach cubic work in n. Recursive array copies also increase peak memory, potentially O(d n²) on highly unbalanced recursion. Use it for small teaching datasets, not large workloads.

## 14. From-Scratch Implementation

Read `impurity` → `information_gain` → `fit` → `_grow` → `_leaves` → `predict`. The classifier supports Gini/entropy and probabilities; the regressor supports squared/absolute error and mean/median leaves. Both search numeric features, recurse, apply stopping rules and export an ASCII tree.

Ties in gain select the first feature/threshold visited (a strict 1e−15 improvement is required); equal class counts choose the first sorted label. Duplicate feature rows can have conflicting labels, so not every leaf can become pure. `max_depth=0` is allowed in the scratch model as a teaching stump; sklearn requires positive integer depth or None. Missing/nonfinite features are rejected by the scratch estimator; use a preprocessing pipeline outside it.

The tests check manual arithmetic and compare controlled examples with sklearn. Different thresholds, floating precision, tie-breaking, stopping and optimization can produce different trees on other data. The scratch implementation is not a drop-in sklearn estimator and does not implement pruning, sample weights, categorical encoding, sparse or multi-output support.

## 15. Scikit-learn Implementation

See [the API and parameter guide](../sklearn/README.md). The Iris example calls `fit`, `predict`, `predict_proba`, `score`, `get_depth`, `get_n_leaves`, `feature_importances_` and `export_text`. The visualization script calls `plot_tree`. The housing project uses `DecisionTreeRegressor` and the pruning script uses `cost_complexity_pruning_path`.

## 16. Evaluation and Optimization

Split before fitting preprocessing. Use stratification for classification when rows are independent. CV compares parameter choices using training rows only; refit the winner on all training data; report final held-out scores. GridSearchCV exhaustively evaluates a finite grid; RandomizedSearchCV samples a fixed number of combinations/distribution draws. Fix seeds for repeatability and compare variability, not only the best mean. Search objects use their configured scoring metric in `score`; individual classifier estimators use accuracy.

Classification metrics: accuracy=(TP+TN)/total; precision=TP/(TP+FP); recall=TP/(TP+FN); F1=2PR/(P+R). Macro scores weight classes equally. A confusion matrix has true classes in rows and predicted classes in columns. ROC-AUC measures ranking over thresholds, not correctness at one threshold; supply probabilities/scores rather than hard labels. For multiclass problems specify an averaging/decomposition strategy. AUC is undefined for a single-class evaluation batch; our monitor returns null for that case.

Log loss is $-\frac1n\sum_i\log p(y_i\mid x_i)$; it penalizes confidently wrong probabilities. Libraries clip exact 0/1 probabilities for numerical stability; this does not make overconfident estimates reliable. Class order must match probability columns.

Regression: MAE=$\frac1n\sum|y-\hat y|$; MSE=$\frac1n\sum(y-\hat y)^2$; RMSE=√MSE; R²=$1-\frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}$. MAE/RMSE have target units; MSE has squared units; R² can be negative. Use `neg_mean_absolute_error` in searches because sklearn scorers follow “larger is better.” Estimator regressor `score` returns R².

## 17. Practical Projects

`examples/practical_projects.py` runs Iris multiclass classification, Breast Cancer binary classification, synthetic loan approval, synthetic customer churn, and housing regression. It also compares Gini/entropy and a standardized Logistic Regression baseline, and demonstrates both search classes. The plot script compares depth, learning curves and full tree structure; the pruning script selects alpha with CV.

The toy loan/churn labels are generated from known formulas plus noise; they are not measured financial/customer outcomes. The small housing CSVs reuse repository educational data. Read [dataset provenance and schemas](../datasets/README.md). The complete end-to-end project is the production loan pipeline.

## 18. Production Practices

The pipeline couples imputation, one-hot encoding and estimator so inference uses training-fitted transformations. Validate named feature schemas and types, persist the entire pipeline with schema/version/seed metadata, evaluate an untouched split, and inspect decision paths in transformed feature space. Numeric strings, unknown columns, infinity and entirely missing rows fail validation; valid unseen category strings use the documented fallback.

The runnable batch monitor reports numeric mean shifts in baseline standard-deviation units, unseen-category rates, missingness changes and labeled-batch performance. A mean-only monitor misses variance, shape and conditional shifts; alerts are heuristic investigation triggers, not proof of model degradation. Labels may arrive late. Track performance by time and meaningful subgroups, compare against a validated baseline, and review before retraining. This example implements reports, not scheduling or an alert delivery service.

The [production guide](../production/README.md) documents commands, artifact safety, inference timing, monitoring thresholds and operational limitations.

## 19. Interview Preparation

Practice the [questions and MCQs](interview_questions.md), then calculate a full split from the [worked examples](worked_examples.md) without running code. Be ready to explain both why a split is selected and why the resulting tree may generalize poorly.
