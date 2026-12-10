# KNN: Concepts, Mathematics and Practice

## 1. Introduction

**What:** K-Nearest Neighbors predicts from nearby labeled training examples. It is supervised because labels are supplied, non-parametric because it does not assume a fixed functional form, and lazy because fitting mostly stores data (and may build a search index). Prediction performs the expensive neighborhood search.

**Internal steps:** validate input → apply training-fitted preprocessing → compute distances → select K neighbors → vote or average → return prediction. Classification labels may be binary or multiclass; regression targets are continuous.

Applications include similar-item retrieval, simple image recognition with useful embeddings, local price estimation and baseline classification. Retrieval itself returns neighbors rather than a predicted label. Strengths: intuitive, nonlinear boundaries, few assumptions, no iterative optimization. Weaknesses: storage, query latency, sensitivity to scaling/noise, dimensionality, imbalance and distribution shift.

## 2. Distance Metrics

Let $x,z\in\mathbb R^d$. The choice of distance defines what “similar” means.

| Metric | Formula | Interpretation and caution |
| :--- | :--- | :--- |
| Euclidean | $\sqrt{\sum_j(x_j-z_j)^2}$ | Straight-line distance; large differences dominate |
| Manhattan | $\sum_j|x_j-z_j|$ | City-block distance; less emphasis on a single large coordinate |
| Minkowski | $(\sum_j|x_j-z_j|^p)^{1/p}$ | Family: p=1 Manhattan, p=2 Euclidean; use p≥1 |
| Chebyshev | $\max_j|x_j-z_j|$ | Largest coordinate difference; limit as p→∞ |
| Hamming | $\frac{1}{d}\sum_j\mathbf1[x_j\ne z_j]$ | Fraction of mismatching symbols; useful for categorical/binary vectors |
| Cosine | $1-\frac{x\cdot z}{\|x\|\|z\|}$ | Direction, not magnitude; undefined for zero vectors |

Cosine **similarity** is the normalized dot product; cosine **distance** is one minus that similarity. Cosine distance is not generally a metric satisfying the triangle inequality, so don't assume tree acceleration supports it. Arbitrary integer category codes do not make Euclidean distances meaningful. Hamming on continuous values usually says almost every coordinate differs.

**Manual calculation:** for x=(1,2), z=(4,6), absolute differences are (3,4). Euclidean = √(9+16)=5; Manhattan=7; Minkowski p=3=∛91≈4.498; Chebyshev=4; Hamming=2/2=1. Dot product=16 and norms are √5 and √52, so cosine distance=1−16/√260≈0.00772.

Run `examples/distance_metrics.py` for NumPy calculations and metric comparisons. Compare metrics using the same training folds rather than the test set. Scaling and representation can matter more than the metric name.

## 3. Choosing K

K is the number of training examples consulted **per query**, not the number of classes or clusters. K=1 adapts to noise (low bias, high variance). Large K smooths neighborhoods (higher bias, lower variance), can erase minority regions, and eventually approaches the global class distribution or target mean.

An odd K reduces two-class uniform-vote ties but does not prevent multiclass or weighted ties. K must not exceed the number of training rows in **any CV training fold**. √n is only a rough starting heuristic, not an optimum.

**Procedure:** reserve a test partition; evaluate candidate K values with training-only cross-validation; inspect mean validation error and spread; choose a suitable K; refit on all training data; evaluate the test partition once. Classification commonly uses stratified folds. Use grouped/time-aware splits when observations are dependent.

**Elbow method:** plot validation error versus K and look for a stable low-error region. There may be no visible elbow and the curve need not be monotonic. This is not the K-means inertia elbow. Choose from validation evidence, not minimum training error. `choosing_k.png` shows fold standard deviation (not confidence intervals).

## 4. Classification

Uniform voting counts neighbors by class. Weighted voting sums their weights. With labels A,A,B and distances 1,1,√10, uniform probabilities are (2/3,1/3); inverse-distance probabilities are approximately (0.8635,0.1365). Both predict A.

Our implementation sorts class labels and resolves equal vote totals to the first sorted label. Equal distances at the K cutoff use original training-row order. These are deterministic policies, not universal mathematical rules; library results can differ on distance ties. With string labels A and B, equal votes choose A. Probabilities are neighborhood vote fractions and are not automatically calibrated confidence.

Binary Breast Cancer and multiclass Iris are in the projects. Plotting two-feature synthetic moons illustrates irregular boundaries: K=1 fits small local pockets; larger K smooths them. Two-dimensional diagrams are an illustration, not a visualization of a full high-dimensional model.

## 5. Regression

Regression replaces voting with an average of numeric labels. For targets 10,20,40 at distances 1,1,√10, uniform prediction is 70/3≈23.333. Weighted prediction is (10+20+40/√10)/(2+1/√10)≈18.413.

Uniform weights can produce step-like predictions as the neighborhood changes; distance weights emphasize closer rows. They do not guarantee a globally smooth function or superiority on test data. A weighted average with nonnegative weights lies between the neighboring minimum and maximum, so KNN cannot extrapolate beyond the observed target range. Classification predicts a discrete label; regression predicts a number. Their distance-search operation is the same.

## 6. Feature Scaling

A house's area measured in thousands and bedroom count measured in single digits create very different raw contributions to Euclidean distance. Changing area units alone can change neighbors. Standardization uses $z_j=(x_j-\mu_j)/\sigma_j$; min-max normalization uses $(x_j-\min_j)/(\max_j-\min_j)$. These statistics must come from training data. StandardScaler does not make a distribution Gaussian; MinMaxScaler does not guarantee unseen values stay in [0,1]. Neither fixes outliers automatically.

Do not fit the scaler on all data before splitting or before CV. A `Pipeline(SimpleImputer, StandardScaler, KNN)` fits imputation and scaling within each training fold. Fit feature selection inside the pipeline too. Test and future samples only call transform. Compare raw, standard and min-max distances with `examples/distance_metrics.py`.

## 7. Advanced Concepts

**Curse of dimensionality:** filling a d-dimensional region at the same resolution needs exponentially more samples as d grows. Irrelevant dimensions add noise; near and far distances may become relatively similar, reducing useful neighborhood contrast. The seeded Gaussian experiment in `advanced_concepts.py` illustrates this trend, not a theorem for every distribution.

**Feature selection:** use domain knowledge, variance filters or supervised selection to remove irrelevant features. `SelectKBest` in the advanced pipeline learns from each CV training fold. PCA is another option when appropriate, also fitted within folds. Validate reductions rather than assuming they always help.

**Missing values:** our NumPy implementation rejects NaN; the production pipeline imputes numeric cells with training medians. The schema rejects entirely missing rows. All-missing training columns need an explicit policy before using custom training data. Missingness may itself carry information; evaluate indicator features where appropriate.

**Imbalance:** majority neighborhoods can overwhelm rare classes. Use stratified validation, per-class recall, macro F1 and confusion matrices. Distance weighting is not class weighting and does not automatically solve imbalance. KNeighborsClassifier has no `class_weight` parameter. Resampling, when used, belongs inside each training fold; consider threshold tuning for binary outcomes on validation data.

| Search | Mechanism | Trade-off |
| :--- | :--- | :--- |
| Brute force | Compare query with every training row | Predictable; often competitive in high dimensions; supports many distances |
| KD-Tree | Axis-aligned recursive partitions | Often useful in low dimensions; pruning degrades with dimensionality |
| Ball Tree | Nested bounding balls | Can suit some distributions/metrics; still data-dependent |

`algorithm='auto'` lets scikit-learn select a strategy. `leaf_size` trades tree size, build time and query work; it is not a regularization parameter. Supported metrics depend on the search backend. All three are exact search methods; approximate neighbors are a separate latency/accuracy trade-off outside this implementation. Run the advanced script to measure fit/query times rather than assuming a tree is faster.

## 8. Mathematics and Complexity

Define $N_K(x)$ as indices of the K smallest distances to x. Then:

$$\hat c(x)=\arg\max_c\sum_{i\in N_K(x)}w_i\mathbf1[y_i=c],\qquad
P(c\mid x)=\frac{\sum_iw_i\mathbf1[y_i=c]}{\sum_iw_i}$$

$$\hat y(x)=\frac{\sum_{i\in N_K(x)}w_i y_i}{\sum_{i\in N_K(x)}w_i}$$

Uniform weights are 1; inverse-distance weights are $1/d(x,x_i)$ when no distance is zero. If exact matches occur among the selected neighbors, assign 1 to those matches and 0 to all nonmatches. This avoids division by zero and averages conflicting duplicate targets. If there are more than K duplicates, the cutoff tie policy determines which are selected.

**Step by step:** train on (0,0)→A/10, (2,0)→A/20, (0,3)→B/40. Query (1,0) gives differences (1,0), (−1,0), (1,−3); squared sums 1,1,10; distances 1,1,√10. For K=3 use the votes/averages in §4–5. For K=1 the first training row wins the equal-distance tie. No target values enter the distance computation.

For n training rows, d features, q queries: storing the data costs O(nd); naive distance computation costs O(qnd). This educational implementation fully sorts n distances per query, adding O(q n log n). Its per-query distance temporaries use O(nd); returned neighbor arrays use O(qK). Partial selection or a heap can avoid a full sort. Tree construction often costs roughly O(n log n) in fixed low dimensions; query performance is data/metric/dimension dependent and can approach a brute-force scan. Fitting is cheap relative to many optimized models, but not free.

## 9. Implementation from Scratch

Read `from-scratch/knn.py` in order: distances → input checks → storage → neighbor sorting → weights → voting/averaging. It supports numeric matrices, single-target regression, finite numeric/string classification labels, six distances, and uniform/distance weighting. It copies training arrays so later caller mutation does not change the fitted model. It deliberately does not implement a scikit-learn estimator interface, indexing trees, sparse matrices or multi-output targets.

Tests compare predictions and probabilities with scikit-learn on seeded tie-free examples. Separate tests specify our own tie policy, manual distances, exact duplicates, invalid K and prediction before fit. Parity on tie-free samples does not imply identical results for every library backend on equal-distance cutoffs.

## 10. Scikit-learn Implementation

See `sklearn/README.md` for `fit`, `predict`, `predict_proba`, `kneighbors`, `score` and all requested parameters. Transform a query through the fitted preprocessing steps before calling an inner estimator's `kneighbors`; neighbor indices refer to rows in the fitted training array, not original DataFrame labels.

## 11. Evaluation and Optimization

Classification: accuracy=(TP+TN)/all; precision=TP/(TP+FP); recall=TP/(TP+FN); F1=2PR/(P+R). A confusion matrix uses true classes as rows and predicted classes as columns. Macro scores average per-class values equally; weighted averages weight by support. Accuracy alone can hide minority failures. Handle undefined precision/recall explicitly (`zero_division=0` in examples).

Regression: MAE=$\frac1n\sum|y_i-\hat y_i|$; MSE=$\frac1n\sum(y_i-\hat y_i)^2$; $R^2=1-\frac{\sum(y_i-\hat y_i)^2}{\sum(y_i-\bar y)^2}$. MAE has target units; MSE has squared units and emphasizes larger errors. R² can be negative and needs care on constant targets. KNN classifier `score` returns accuracy; regressor `score` returns R².

GridSearchCV exhaustively enumerates a specified finite grid. RandomizedSearchCV samples combinations (or distributions) with a fixed random seed in our example. Tune K, weights and metric/p with training-only CV. Negative MAE scores follow scikit-learn's “larger is better” convention. Report variability, not only a best score. Extensive reuse of validation results can overfit selection; nested CV gives a cleaner performance estimate when comparing many workflows.

## 12. Practical Projects

`practical_projects.py` runs Iris (3 classes), Breast Cancer (2 classes), distance comparisons on the same folds, K/weight/p searches, a standardized Logistic Regression baseline, and offline housing regression. Housing uses existing educational repository data with a predefined train/test split. These are demonstrations, not evidence of real-world deployment performance.

**Exercise:** change the candidate K values and observe CV scores before examining the final test score. Remove the housing `decorative_index` inside a validated feature-selection workflow. Explain why raw area can dominate distance. For the Breast Cancer label mapping, inspect `target_names` instead of assuming class 1 means malignant.

## 13. Production Practices

The production guide covers a reusable pipeline, training-only search, named numeric input validation, full-pipeline Joblib save/load, held-out metrics, reproducible predictions and batch inference latency. New feature values are allowed, but extra/missing columns and invalid types are rejected. Numeric values far outside training experience still receive a prediction; schema validation cannot guarantee a reliable prediction under distribution shift.

## 14. Interview Preparation

Continue with [questions, worked answers, coding exercises and MCQs](interview_questions.md). Explain a manual prediction first, then justify scaling, K selection, complexity and failure cases. Being able to call `fit()` is only the beginning.
