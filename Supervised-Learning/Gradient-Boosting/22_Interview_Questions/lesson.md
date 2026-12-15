# 22 · Gradient Boosting interview practice

Cover the answer column. For each response give a numerical example or reproduce it with a script from [the guide](../README.md).

## Conceptual (30)

| # | Question | Answer |
|---:|---|---|
| 1 | What is boosting? | A sequence of learners whose contributions combine to improve an ensemble. |
| 2 | What makes a learner weak? | On its own it captures limited signal, often just an edge over chance in binary theory. |
| 3 | What is an additive model? | A constant plus a sum of fitted functions. |
| 4 | What changes between stages? | The current scores and therefore the targets or weights for the next learner. |
| 5 | Why use trees? | They fit nonlinear corrections and interactions without demanding a linear feature relation. |
| 6 | What is a stump? | A tree with one split and two terminal regions. |
| 7 | What does bagging average? | Fits trained on bootstrap samples of the original dataset. |
| 8 | How does a random forest add diversity? | It randomizes features considered at splits as well as sampling rows. |
| 9 | How does classic AdaBoost focus on mistakes? | It increases the relative training weight of misclassified rows. |
| 10 | What is a heterogeneous ensemble? | One combining different learner families. |
| 11 | How do soft votes work? | Average aligned class probabilities and choose the highest. |
| 12 | Why train a stack on out-of-fold scores? | To prevent the meta-model from learning from optimistic in-sample predictions. |
| 13 | What is a residual? | Observed response minus fitted value. |
| 14 | What is a pseudo-residual? | The negative loss derivative with respect to the current raw prediction. |
| 15 | When do the two match exactly? | For half squared loss. |
| 16 | Why fit regression trees for labels? | The loss derivatives are numerical quantities. |
| 17 | What is a raw score? | A model output before applying an inverse link. |
| 18 | What does sigmoid do? | It converts a binary logit into a probability. |
| 19 | What does softmax do? | It normalizes exponentiated class scores to unit sum. |
| 20 | What is shrinkage? | Scaling each fitted correction by a learning rate. |
| 21 | What does n_estimators bound? | The number of boosting stages. |
| 22 | Which loss targets a median? | Absolute loss or pinball loss at q=0.5. |
| 23 | What is Huber loss useful for? | Limiting the influence of very large residuals. |
| 24 | What is early stopping? | Ending training when monitored improvement stalls. |
| 25 | What is stochastic boosting? | Fitting successive trees on random subsets of rows. |
| 26 | How does feature subsampling differ? | It limits candidate predictors at a split. |
| 27 | What does maximum depth control? | Path length and potential interaction order. |
| 28 | Why set minimum leaf support? | To reduce unstable predictions for tiny groups. |
| 29 | What is histogram binning? | Replacing values with compact intervals used for candidate splits. |
| 30 | How does calibration differ from thresholding? | Calibration adjusts probability estimates. A threshold converts scores into actions. |

## Mathematical (20)

| # | Question | Answer |
|---:|---|---|
| 31 | Derive the best squared-loss constant. | Solve Σ(c−y)=0 to obtain the mean. |
| 32 | Why does a median minimize MAE? | The counts on either side balance the subgradient. |
| 33 | What is the starting logit for prevalence 0.2? | ln(0.2/0.8) ≈ −1.386. |
| 34 | Differentiate full squared error in z. | The derivative is 2(z−y). |
| 35 | What is the Huber direction for residual −7 and δ=2? | Clip −7 to −2. |
| 36 | What is pinball loss at q=.9 and residual −3? | −3 times −0.1 gives 0.3. |
| 37 | Derive the binary log-loss gradient. | Differentiate log(1+exp z)−yz to get p−y. |
| 38 | What is its curvature at p=.8? | p(1−p) = .16. |
| 39 | What is the softmax direction for class two at equal three-way scores? | [−1/3,2/3,−1/3]. |
| 40 | What step solves squared-loss line search? | The dot product of residuals with h divided by the squared norm of nonzero h. |
| 41 | What is the optimal squared leaf for [−4,−2]? | Their mean −3. |
| 42 | What follows a score of 6 with rate .5 and correction −3? | 4.5. |
| 43 | What is the regression split gain for two groups of size 2 and means ±3? | 2×2/4 times 36 = 36 SSE units. |
| 44 | What does ten percent shrinkage leave after three ideal corrections? | 0.9 cubed = 72.9% of the original residual. |
| 45 | Derive a regularized Newton step. | Solve G+(H+λ)w=0 for w=−G/(H+λ). |
| 46 | How many trees for 15 classic stages and three classes? | 45. |
| 47 | How many leaves at most for depth four? | 16 for a binary tree. |
| 48 | What is F1 for TP=1, FP=1 and FN=2? | 2/(2+1+2) = 0.4. |
| 49 | What is R² with SSE=20 and total variation 80? | 1−20/80 = 0.75. |
| 50 | How many rows are excluded at subsample=.7 with 200 rows? | 60. |

## Coding (20)

| # | Question | Answer |
|---:|---|---|
| 51 | How do you initialize a floating prediction vector? | Use `np.full(len(y), float(y.mean()))` for squared loss. |
| 52 | How do you get the node IDs per row? | Call `tree.apply(X)`. |
| 53 | How do you avoid shared staged arrays? | Yield `score.copy()`. |
| 54 | How do you evaluate stable binary log loss? | Use `np.logaddexp(0, z) - y*z`. |
| 55 | How do you stabilize softmax? | Subtract the largest score per row before exponentiating. |
| 56 | How can you validate a derivative? | Use centered finite differences away from corners. |
| 57 | How do you fit Huber regression? | Use `GradientBoostingRegressor(loss="huber")`. |
| 58 | How do you fit an upper quantile? | Use `loss="quantile", alpha=.9` in the regressor. |
| 59 | How do you retrieve logits? | Call `decision_function(X)` on the classic classifier. |
| 60 | How do you map a probability column to a label? | Read `classes_`. |
| 61 | How do you inspect stage predictions? | Iterate through `staged_predict(X)`. |
| 62 | How do you monitor per-stage class probabilities? | Iterate through `staged_predict_proba(X)`. |
| 63 | Where is the first fitted tree? | At `estimators_[0, 0]` for a classic estimator. |
| 64 | How do you enable OOB diagnostics? | Set `subsample` below one in the classic estimator. |
| 65 | How do you activate internal patience? | Set `n_iter_no_change` and choose validation_fraction and tol. |
| 66 | How do you add trees to a fitted classic model? | Enable warm_start, increase n_estimators and refit on the same data. |
| 67 | How do you tune depth through a pipeline named step gb? | Search `gb__max_depth`. |
| 68 | How do you assign row importance? | Pass `sample_weight` to fit or route it to the estimator step. |
| 69 | How do you choose a threshold using training data? | Use out-of-fold predict_proba scores, then optimize a chosen validation metric. |
| 70 | How do you persist feature engineering? | Save the full pipeline with an importable transformer and compatible versions. |

## Scenarios (15)

| # | Question | Answer |
|---:|---|---|
| 71 | Training error vanishes while validation worsens. What changes? | Stop earlier and restrict depth or leaf size. |
| 72 | Both errors remain high at a tiny rate. What first? | Inspect whether validation is still improving at the last stage. |
| 73 | A few prices dominate the fit. What experiment helps? | Check unit errors and compare robust losses. |
| 74 | Only three fraud positives occur in testing. What do you report? | Exact counts, uncertainty and a need for more positive cases. |
| 75 | Review capacity is fixed. Which threshold matters? | Validate precision and recall at the available alert volume. |
| 76 | Inference is too slow. What do you profile? | Preprocessing and tree traversal separately across batch sizes. |
| 77 | Training takes too long on many rows. What can help? | Benchmark histogram splits and early stopping. |
| 78 | Numeric values are missing in production. What do you deploy? | The fitted imputation pipeline or a tested model with native missing routing. |
| 79 | A feature must have nondecreasing effect. What helps? | Set a positive monotonic constraint and validate it on ordered grids. |
| 80 | A categorical code has no meaningful order. What representation works? | Use native categorical support or a fold-fitted one-hot encoder. |
| 81 | A model beats all baselines suspiciously. Where do you look? | Check future information, duplicates, target-derived features and split leakage. |
| 82 | Scores rank well but confidence is poor. What next? | Evaluate calibration on independent folds using log loss. |
| 83 | The churn API sees a new contract type. What happens here? | The schema rejects it until the versioned input policy is updated. |
| 84 | A model artifact is missing. What should startup do? | Fail clearly and restore or train a compatible trusted bundle. |
| 85 | A release increases p95 latency. What is the safe response? | Compare equivalent traffic and roll back to the last validated release if limits are breached. |

## Advanced (15)

| # | Question | Answer |
|---:|---|---|
| 86 | What makes functional descent different? | The optimization variable is a function evaluated across the training observations. |
| 87 | Why call tree fitting a projection? | It approximates the unrestricted negative gradient within a restricted learner class. |
| 88 | Why can the optimal leaf differ from the fitted gradient mean? | The original loss may have different scale and curvature than the tree fitting criterion. |
| 89 | How can Hessians guide a split? | Compare regularized quadratic reductions for the children and parent. |
| 90 | What does L1 do to a Newton leaf? | It soft-thresholds the summed gradient before division by regularized curvature. |
| 91 | Why can saturated logits be unstable? | Tiny Hessian sums can inflate steps. Regularize or guard small denominators. |
| 92 | Why does multiclass curvature couple classes? | Changing one score alters every probability through the softmax denominator. |
| 93 | How do leaf-wise and level-wise growth differ? | One prioritizes the largest available improvement. The other progresses by depth. |
| 94 | What is an interaction constraint? | A restriction on which predictors may share a decision path. |
| 95 | Why might two predicted quantiles cross? | Separate objectives impose no joint ordering. |
| 96 | Why can OOB changes be noisy? | Different stages exclude different rows and previous stages may have used those rows. |
| 97 | Why is permutation importance small for redundant predictors? | Another predictor can retain much of the same information. |
| 98 | How do partial dependence and SHAP differ? | One averages responses to feature changes. The other allocates a prediction relative to a baseline. |
| 99 | How does training cost differ from prediction cost? | Training searches splits over rows and features. Prediction follows one path per tree. |
| 100 | How do you distinguish covariate drift from concept drift? | Track changes in feature distributions separately from changes in outcomes conditional on features. |

## Practice

Draw five questions, one from each section. Rehearse a two-minute explanation using a project result and a limitation for each.
