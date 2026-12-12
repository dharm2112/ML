# Random Forest: Beginner to Advanced

## 1. Introduction

A single Decision Tree can change substantially when a few training observations change. Random Forest trains many randomized trees and combines their predictions, often reducing that instability. It is a supervised, homogeneous ensemble: every base model is a tree, fitted using labeled examples. Classification returns labels/probabilities; regression returns numerical values.

Applications include tabular classification, customer behavior modeling, anomaly-related classification with labeled examples, and nonlinear regression. Strengths include interactions, nonlinear patterns, little need for scaling, and useful baseline performance. Costs include larger artifacts, slower training/inference than one tree, weaker global interpretability and limited extrapolation. A linear model learns a global coefficient vector; a forest averages local tree regions. Neither is universally best.

## 2. Ensemble Learning

An ensemble combines models to exploit complementary errors. **Homogeneous** ensembles use one learner family (forests); **heterogeneous** ensembles mix families (tree + logistic model + KNN).

| Method | How models are combined | Main idea |
| :--- | :--- | :--- |
| Bagging | Independently fit models on resampled data, then aggregate | Reduce variance through averaging |
| Boosting | Sequentially add models to correct a loss/error signal | Build a strong predictor through additive improvement |
| Stacking | Train a meta-model on out-of-fold base predictions | Learn how to combine models without in-sample meta-training leakage |
| Voting classifier | Combine class votes or probabilities | Simple heterogeneous or homogeneous combination |

Hard voting counts predicted labels. Soft voting averages class probabilities, which should have consistent class ordering and reasonably meaningful calibration. Stacking must generate its meta-training inputs out of fold. Boosting trees cannot generally be trained independently in the same way as bagged trees. Combining highly similar poor models will not magically create a strong ensemble.

## 3. Bootstrap Sampling

Bootstrap sampling draws observations **with replacement**. Duplicates are allowed; a sample of n draws from n rows normally contains fewer than n distinct rows. Drawing all n rows without replacement just permutes the same dataset and supplies no row-sampling diversity.

For n source rows and m independent draws, a particular row is omitted with probability:

$$P(\text{OOB})=(1-1/n)^m.$$

Its probability of appearing at least once is $1-(1-1/n)^m$, not m/n. For m=n and large n, the OOB probability approaches $e^{-1}\approx0.3679$ and expected unique fraction approaches 0.6321. The finite-n formula matters for small samples. Expected unique count is $n[1-(1-1/n)^m]$; expected occurrence count of one row is m/n.

Example: population [A,B,C,D,E], bootstrap [A,D,D,C,C] leaves B and E OOB. This one sample has 60% unique rows; 63.2% is an asymptotic expectation, not a fixed rule. `max_samples` changes m and hence OOB availability and per-tree data size. “Random sampling” is ambiguous unless replacement and sample size are specified.

## 4. Bagging

Bootstrap aggregating fits each base learner on its own bootstrap sample, then averages predictions or votes. Training can proceed independently across trees. Highly variable trees often benefit: their individual perturbations partly cancel. Bagging generally targets variance more directly than bias.

Ordinary bagged trees can consider every feature at each split. Random Forest adds random feature subsets **at each node**, encouraging trees to use different predictors. Bagging libraries can also randomize columns per estimator; that is not the same as drawing a fresh subset at every split. The comparison script includes `BaggingClassifier` and `BaggingRegressor` as well as forests.

## 5. Internal Workflow

1. Draw a bootstrap sample, retaining row indices and its OOB complement.
2. At a tree node, draw m candidate features without replacement from d features.
3. Find the best valid split among those features using a tree impurity criterion.
4. Grow children recursively until stopping rules apply.
5. Repeat for B independently randomized trees.
6. Predict with every tree; average class probabilities or numeric predictions.
7. If requested, aggregate OOB predictions using only eligible trees for each row.

Randomness controls *which samples/features are available*; the default Random Forest splitter still seeks a good threshold among its candidates. Extra Trees introduces additional threshold randomness. Our NumPy implementation stores trees, bootstrap indices, OOB indices and sampled node-feature subsets so these steps can be inspected directly.

## 6. Random Feature Selection

Suppose d=9 and `max_features='sqrt'`: each node considers floor(√9)=3 features. With uniform sampling, any particular feature has probability m/d=1/3 of being offered to that node. Being offered is not the same as being selected as the best split.

Smaller subsets can reduce tree correlation, but may weaken trees by hiding useful features. Larger subsets can strengthen individual trees while making them similar. Tune this trade-off. For log2 selection use max(1,floor(log₂d)); for a fraction f, the teaching implementation uses max(1,floor(fd)).

Our scratch tree samples a fixed candidate count and stops if none produces a positive valid gain. Optimized library trees may inspect more features when needed to find a valid partition, so exact trees need not match. Feature subsets are redrawn at **every visited split candidate node**, not once for the entire forest or once per tree.

## 7. Voting and Aggregation

Hard voting predicts $\arg\max_c\sum_{b=1}^B\mathbf1[h_b(x)=c]$. Probability averaging predicts:

$$\bar p_c(x)=\frac1B\sum_{b=1}^B p_{b,c}(x),\qquad \hat y(x)=\arg\max_c\bar p_c(x).$$

For probabilities of class 1 [0.49,0.49,0.99], hard voting chooses class 0 by two votes to one, but mean probability is 0.656667 and soft voting chooses class 1. **Scikit-learn forests average probabilities**, as does the scratch default; `predict_hard` explicitly demonstrates label voting. This behavior is described in the [scikit-learn ensemble guide](https://scikit-learn.org/stable/modules/ensemble.html#forest).

Probability columns must align across trees even when a bootstrap sample lacks a class. Our code maps each tree's `classes_` into the global class array. Equal aggregate scores choose the first sorted label deterministically. Multiclass aggregation uses the same formula with one probability column per class.

Regression uses $\hat f(x)=B^{-1}\sum_b f_b(x)$. An illustrative weighted ensemble uses $\sum_b w_b f_b(x)/\sum_b w_b$ with nonnegative weights, but standard RandomForestRegressor uses equal tree weights. `class_weight` and training `sample_weight` do not mean tree-level aggregation weights. Any learned weights require independent validation.

## 8. Out-of-Bag Evaluation

For row i, collect only trees whose bootstrap samples omitted i. Average their probabilities/predictions and compare with its target. Each row has a different eligible set. OOB therefore reuses training rows for evaluation without using that same row inside its voting trees.

With B trees and m draws, expected OOB vote count per row is $B(1-1/n)^m$. With few trees some rows have zero OOB votes. Our scratch model records counts/coverage, leaves such predictions as NaN, warns, and scores covered rows only. If no rows are covered, the score is NaN. Regression R² is also NaN when fewer than two covered targets or zero target variance make the denominator undefined.

The sklearn default OOB score is accuracy for classification and R² for regression; `bootstrap=True` is required. OOB is not identical to held-out test accuracy. Its trees train on bootstraps of the training set, its vote counts vary, and repeated OOB-based tuning can overfit the estimate.

**Preprocessing caveat:** a pipeline imputer or feature selector fitted on the entire training partition has seen values from rows later called OOB by the forest. Label-driven global preprocessing is especially problematic. Forest OOB is not a full-pipeline cross-validation substitute. We demonstrate OOB on complete numeric data and use fold-local preprocessing plus an untouched test set in production. Entity groups and future prediction also require appropriate grouped/time splits; OOB does not solve dependence leakage.

## 9. Bias and Variance

For squared-error regression, expected prediction error decomposes into squared bias, variance and irreducible noise under the usual fixed-x data-generating assumptions. Bias is systematic deviation of the expected learned predictor from the true conditional mean; variance measures how learned predictions change across training sets.

If tree predictions have equal variance σ² and pairwise correlation ρ, variance of their mean is:

$$\operatorname{Var}(\bar f)=\sigma^2\left[\rho+\frac{1-\rho}{B}\right].$$

Increasing B shrinks the uncorrelated component, but the correlated floor ρσ² remains. This idealized formula explains why feature randomness matters; it is not a direct formula for classification accuracy. Additional trees usually stabilize a forest, but validation metrics need not improve monotonically. More trees increase runtime and memory. Shallow trees/large leaves can underfit; highly flexible forests can still overfit noisy or leaky data. More trees alone do not repair bad splits or labels.

## 10. Hyperparameters

The [complete parameter table](../sklearn/README.md#hyperparameters) covers every requested control: tree count, criterion, depth, sample/leaf limits, features, bootstrap/sample size, leaf budgets, impurity decrease, class weights, OOB, seeds and parallelism. Distinguish controls that alter tree strength, tree correlation, computational cost or reproducibility. Tune a compact justified grid before expanding the search. The scripts compare both `n_estimators` and `max_features`.

## 11. Feature Importance

**Mean decrease in impurity (MDI):** aggregate each feature's sample-weighted impurity reductions across split nodes and trees, then normalize. It describes training split usage. Features with many possible thresholds/high cardinality can be favored; correlated features can share or substitute for importance. A forest does not turn this into causal evidence.

**Permutation importance:** freeze a model, evaluate it on held-out data, repeatedly shuffle a feature, and measure the score decrease. Report mean and spread. Correlated alternatives may hide a feature's contribution; unrealistic permutations can distort the estimate; negative values can occur from noise or harmful reliance. If you use importance for selection, put selection inside training folds and reserve fresh evaluation data.

The plot compares training MDI with held-out permutation macro-F1 changes for a frozen Breast Cancer model. Their scales are different; MDI sums to one, permutation scores need not. The advanced script places `SelectFromModel` inside a pipeline passed to CV.

## 12. Classification

Iris illustrates three-class probabilities; Breast Cancer and synthetic loan/churn/credit/fraud illustrate binary problems. Leaf class proportions are averaged; they are not automatically calibrated event probabilities. Small pure leaves can be overconfident. Larger leaves and validated calibration can help.

For imbalance, inspect per-class precision/recall, macro F1 and confusion matrices rather than accuracy alone. `class_weight='balanced'` uses inverse class-frequency weighting; `balanced_subsample` adjusts weights per bootstrap sample. Weighted fitting does not guarantee better minority detection or probability calibration.

The fraud project uses a weighted forest and **out-of-fold training probabilities** to choose a class-1 threshold maximizing F1 over a declared candidate set. It then refits on training rows and evaluates the held-out CSV once. This is a teaching objective, not a business-optimal fraud policy; real false-positive/false-negative costs and delayed labels require separate decisions. The threshold-selection score itself is optimistic after searching it; final test performance is the independent check.

## 13. Regression

Each tree uses numerical target dispersion for splitting and a constant prediction per leaf. Squared-error splitting minimizes within-leaf variance and predicts leaf means; absolute-error splitting uses medians and can be slower. Forest aggregation averages the trees' predictions even when each tree's criterion is absolute error.

For targets [1,2,3,8,9,10], a split after 3 yields leaf means 2 and 9 and variance reduction 12.25 (see worked examples). Averaging many step functions creates a less variable curve, but does not create reliable extrapolation. Predictions remain combinations of leaf summaries inside observed target ranges. The housing, student, sales and crop examples report MAE, MSE, RMSE and R². The toy sales data are independent synthetic rows, not a time-series forecast.

## 14. Advanced Concepts

**Extra Trees:** Extremely Randomized Trees add random threshold choices to feature sampling. sklearn ExtraTrees defaults to using the full dataset rather than bootstrap sampling; options can change this. Extra randomness can reduce variance and change bias; compare empirically. Both classifier and regressor are run in the comparison script.

**Correlated features:** alternative predictors can substitute across trees, dilute importance and produce misleading perturbation-based explanations. Feature selection is a modeling step, not proof that excluded predictors are irrelevant. Train it inside folds.

**Missing/categorical data:** native missing-value support varies with library version/options. The module uses explicit training-fitted imputers for consistent behavior and one-hot encoding for nominal strings. Unseen categories map to the encoder's all-zero block; monitoring records their rate. Scaling is usually unnecessary for tree thresholds, but the Logistic/KNN comparison pipelines scale their inputs.

**PDP and ICE:** partial dependence averages predictions when a feature is replaced by a grid value across a reference dataset. Individual conditional expectation draws each row's corresponding curve; averaging ICE yields PDP for that setup. Correlated inputs can make these interventions unrealistic. The supplied plot uses independent synthetic features and a fitted regression forest.

**SHAP:** Shapley additive explanations distribute a prediction-minus-baseline difference over features by averaging marginal contributions across coalitions. Our executable explainer exactly enumerates all subsets of the four raw loan features using a saved training background, explaining class-1 probability. This is an interventional empirical-background game: it breaks dependencies between fixed and background features, so it is not a causal claim or a conditional-distribution explanation. Grouping raw categorical columns also avoids treating one-hot bits as unrelated players.

The optional SHAP library's TreeExplainer is optimized for tree models and supports different dependence/output choices; see its [official documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html). Our implementation does **not** call or claim to reimplement Tree SHAP's optimized algorithm. It is exact for its explicitly defined small-feature game and exponentially expensive for many features.

## 15. Mathematics and Complexity

See [worked mathematics](worked_examples.md) for bootstrap probabilities, hard/soft aggregation, regression, variance/correlation, feature selection and OOB examples.

For B trees, n rows, m candidate features and average depth h, prediction costs roughly O(Bh) per row plus preprocessing; model storage scales with total node count and class/output summaries. Optimized balanced CART training is often approximated by O(Bmn log n), but sorting, sample sizes, depth, parallelism and implementation details affect actual cost. Imbalanced trees can be much worse.

The teaching CART exhaustively recomputes child impurities for thresholds, so it is substantially slower than optimized sklearn; its per-node work is roughly quadratic in node sample count before additional counting/sorting overhead. Bootstrap arrays cost O(Bn) storage in the scratch implementation. The SHAP helper evaluates 2^d coalitions per row against k background samples, so cost includes O(2^d k) model evaluations. It is capped at eight features/ten query rows.

## 16. From-Scratch Implementation

`tree.py` adapts this repository's NumPy Decision Tree with fresh feature sampling at every node. `random_forest.py` supplies bootstrap indices, multiple fitted trees, class-aligned probability averaging, hard voting, numeric averaging and per-row OOB prediction/counts. No sklearn tree/forest is used in the implementation.

The classifier supports finite numeric/string labels and the regressor finite single targets. Dense finite numeric matrices are required. Fit copies/partitions data into tree nodes; forest instances are reproducible for a fixed seed. Ties choose the smallest sorted class. Scratch trees stop when the sampled candidate features offer no positive valid gain, including zero-gain XOR starts. Unsupported features include sample/class weights, pruning, sparse arrays, multi-output, parallel fitting and sklearn clone protocol. These are teaching limitations, not hidden production features.

Tests reconstruct OOB results using only excluded trees, check missing-class alignment, exercise zero coverage, verify sampling/reproducibility and compare controlled no-bootstrap cases with sklearn. General forests need not match tree-for-tree because random streams, threshold precision and split search differ.

## 17. Scikit-learn Implementation

The [API tour](../sklearn/random_forest.py) exercises classifier/regressor `fit`, `predict`, `predict_proba` (classifier), `score`, `estimators_`, `feature_importances_`, `oob_score_`, `n_features_in_` and `n_estimators`. The plot script visualizes three individual trees and compares tree-level versus forest regression predictions. Inner sklearn classifier trees may use encoded class indices; interpret them using the forest's class mapping.

## 18. Evaluation and Optimization

Reserve a test set before preprocessing. Use stratified splits and StratifiedKFold for independent classification rows; KFold for regression examples. Use group or chronological splits when required by the prediction setting. Cross-validate the entire preprocessing/model pipeline. GridSearchCV enumerates a finite grid; RandomizedSearchCV samples candidates with a fixed seed. The search object's `score` uses its configured scorer, not necessarily accuracy/R².

Classification: accuracy=(TP+TN)/N; precision=TP/(TP+FP); recall=TP/(TP+FN); F1=2PR/(P+R). Macro averages give each class equal weight. Confusion matrices have actual labels in rows and predicted labels in columns. ROC-AUC evaluates ranking and requires scores/probabilities; it is undefined for a one-class batch. Multiclass examples use one-versus-rest AUC. Log loss penalizes low probability assigned to the true label and exposes overconfidence.

Regression: MAE=mean absolute residual; MSE=mean squared residual; RMSE=√MSE; R²=1−residual sum of squares/total sum of squares. R² can be negative and is undefined without target variation under the raw formula. MAE/RMSE have target units; MSE has squared units. Regression tuning uses negative MAE so higher is better.

Avoid repeatedly tuning on test metrics. Compare model size, latency, memory and accuracy. Use one parallelization level: setting both search and forest to unrestricted workers can oversubscribe a machine. Teaching scripts use `n_jobs=1` for predictable resource use. Batching predictions and loading an artifact once avoid repeated overhead; depth and tree count affect latency.

## 19. Practical Projects

All requested projects run in one script: Iris, Breast Cancer, loan approval, customer churn, credit risk, fraud detection, housing, student performance, sales and crop yield. The [dataset guide](../datasets/README.md) specifies schemas/provenance and synthetic status. Results are saved to `outputs/project_metrics.json`.

The comparison script uses the same training/test partitions and macro-F1 scoring for Decision Tree, Bagging, Random Forest, Extra Trees, Logistic Regression and KNN. It also compares bagging/forest/Extra Trees regression. These are fixed baseline comparisons, not equally exhaustive hyperparameter searches. Tree-count/max-features plots are validation experiments, not promises that more trees or fewer features always help.

## 20. Production Practices

The [production guide](../production/README.md) documents a complete local workflow: typed named schema, missing/categorical handling, fold-local tuning, full-pipeline Joblib persistence, versioned artifact/metadata, data hash, load-once inference, latency, SHAP and batch drift/performance reports. Saved preprocessing is reused rather than refitted on future input.

The monitor checks numeric mean shifts, unseen-category rates and missingness changes and reports labeled-batch performance. It does not detect every kind of drift, schedule itself or automatically retrain. Synthetic business fixtures are not deployable financial/customer decision policies. Frozen environments, access control, monitoring baselines, calibration and application-specific validation remain deployment work.

## 21. Interview Preparation

Work through [interview questions and MCQs](interview_questions.md), then solve the numerical examples without code. Be able to explain the distinction between bootstrap rows, node-level feature randomness, OOB trees and held-out test data, and why averaging correlated trees has diminishing returns.
