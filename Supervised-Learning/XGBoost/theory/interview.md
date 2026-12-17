# 25 · XGBoost interview practice

Cover the answers. Derive each formula and check each API call against the [course examples](../README.md).

## Conceptual (30)

| # | Question | Answer |
|---:|---|---|
| 1 | What does XGBoost mean? | Extreme Gradient Boosting. |
| 2 | What is the ensemble score? | An initial margin plus contributions from the selected boosting rounds. |
| 3 | Why build trees sequentially? | Each new tree needs derivatives evaluated at current scores. |
| 4 | Why can classification use regression trees? | Their leaves predict real changes to class margins. |
| 5 | How is a forest different? | It averages independently fitted randomized trees. |
| 6 | How does AdaBoost emphasize mistakes? | Classic AdaBoost increases relative weights on misclassified examples. |
| 7 | What does XGBoost add to classical gradient fitting? | Regularized leaf and split scoring with curvature and scalable tree construction. |
| 8 | What is a weak learner? | A limited predictor that captures some useful signal. |
| 9 | What is a pseudo-residual? | A negative loss gradient with respect to a raw prediction. |
| 10 | What is the Hessian? | The second derivative or matrix of second partial derivatives. |
| 11 | What is a margin? | The model output before the objective’s inverse link. |
| 12 | What is an objective? | A training criterion combining loss and penalties. |
| 13 | What is a metric? | A quantity used to assess predictions or guide stopping. |
| 14 | What is a leaf weight? | The score assigned to observations routed to a terminal region. |
| 15 | What is gain? | The improvement from replacing a parent with child regions. |
| 16 | What is cover? | For a tree node it is the summed training Hessian mass. |
| 17 | What does gamma control? | The improvement required to justify another split. |
| 18 | What does alpha encourage? | Zero or smaller leaf outputs via L1 thresholding. |
| 19 | What does lambda change? | It adds curvature and shrinks optimal weights. |
| 20 | What does eta scale? | Each new tree’s contribution. |
| 21 | What is a histogram cut? | A boundary between feature bins considered for splitting. |
| 22 | Why keep a missing direction? | Rows with no observed value still need a branch. |
| 23 | What is a categorical partition? | A membership test sending a subset of levels together. |
| 24 | What is DART? | Boosting with temporary dropout and rescaling of tree contributions. |
| 25 | What does gblinear learn? | A linear predictor with coefficients and intercept. |
| 26 | What is a query group? | Items competing within one ranking request. |
| 27 | What is early stopping? | Ending training after monitored validation progress stalls. |
| 28 | What is calibration? | Agreement between predicted probabilities and observed frequencies. |
| 29 | What does TreeSHAP explain? | Contributions from input features to a tree prediction relative to a baseline. |
| 30 | What does model drift monitoring require? | Prediction and input monitoring plus delayed outcomes to assess actual performance. |

## Mathematical (25)

| # | Question | Answer |
|---:|---|---|
| 31 | Differentiate half squared loss. | For prediction z and response y, g=z−y and h=1. |
| 32 | What is the full squared gradient at z=6 and y=2? | 2(6−2)=8. |
| 33 | What is the best constant for [2,4,8,10] under squared loss? | The mean 6. |
| 34 | How do you get a logistic base margin for .25? | log(.25/.75)≈−1.099. |
| 35 | What is sigmoid of zero? | 1/(1+1)=.5. |
| 36 | What is binary g at p=.7 and y=1? | .7−1=−.3. |
| 37 | What is its curvature? | .7×.3=.21. |
| 38 | What are softmax probabilities for logits [0,0,0]? | One third each. |
| 39 | What is an off-diagonal softmax Hessian entry at equal three-class scores? | −1/9. |
| 40 | What does a Taylor update of 2 contribute for g=−3 and h=1? | −6+2=−4 before penalties. |
| 41 | Derive the leaf optimum without L1. | Set G+(H+λ)w to zero to get −G/(H+λ). |
| 42 | What weight follows G=6,H=2,λ=1? | −6/3=−2. |
| 43 | Soft-threshold G=−6 at α=2. | The signed excess is −4. |
| 44 | Why is the weight zero at G=1,α=2? | The absolute gradient lies inside the L1 threshold. |
| 45 | What is the minimized leaf score for G=6,H=2,λ=1? | −36/(2×3)=−6 before gamma. |
| 46 | What is gain for opposite gradients ±6 with H=2 each and λ=1? | Two benefits of 6 minus zero parent benefit gives 12 before gamma. |
| 47 | What remains if γ=3 under the paper scaling? | 12−3=9. |
| 48 | What does eta=.2 do to weight −2? | The applied contribution is −.4. |
| 49 | How many balanced logistic rows reach child weight 2 at p=.5? | Eight rows of .25 each. |
| 50 | What percentage of 64 columns remains after three .5 sampling fractions? | About 12.5%, or eight columns. |
| 51 | How many comparisons for 50 depth-four trees on one row? | At most 200 for one tree per round. |
| 52 | What is binary DCG@3 for [1,0,1]? | 1+1/log₂4=1.5. |
| 53 | What is average precision for hits at ranks 1 and 3 with two relevant items? | The average of 1 and 2/3 is .8333. |
| 54 | What is pinball loss for residual −2 and q=.9? | (.9−1)×−2=.2. |
| 55 | What is precision for 14 true and 10 false alerts? | 14/24≈.583. |

## Coding (25)

| # | Question | Answer |
|---:|---|---|
| 56 | How do you install the module dependencies? | Run `python -m pip install -r production/requirements.txt` from the module root. |
| 57 | How do you build a two-level tree ensemble? | Set `max_depth=2` on XGBRegressor or XGBClassifier. |
| 58 | How do you request CUDA histograms? | Set `device="cuda", tree_method="hist"` and verify the trained configuration. |
| 59 | How do you inspect constructor settings? | Use `get_params()`. |
| 60 | How do you change the stage budget? | Call `set_params(n_estimators=80)` before fitting. |
| 61 | How do you set wrapper patience? | Set `early_stopping_rounds` in the constructor and pass eval_set to fit. |
| 62 | How do you get the validation history? | Use `evals_result()` after fitting with evaluation data. |
| 63 | How do you convert best_iteration=21 to a round count? | Add one to obtain 22. |
| 64 | How do you retrieve the positive probability? | For labels 0 and 1 use `predict_proba(X)[:, 1]`. |
| 65 | How do you obtain raw margins? | Pass `output_margin=True` to predict. |
| 66 | How do you inspect leaf indices in the wrapper? | Use `apply(X)`. |
| 67 | How do you get the native model? | Call `get_booster()`. |
| 68 | How do you inspect a first split? | Read `get_dump(with_stats=True)[0]`. |
| 69 | How do you retrieve summed gain? | Use `get_score(importance_type="total_gain")`. |
| 70 | How do you create a weighted native matrix? | Use `xgb.DMatrix(X, label=y, weight=w)`. |
| 71 | How do you reuse histogram cuts on validation? | Pass `ref=qtrain` to QuantileDMatrix. |
| 72 | How do you select the first five rounds? | Use `booster[:5]` or `iteration_range=(0,5)`. |
| 73 | How do you add three rounds to a checkpoint? | Pass `num_boost_round=3` and `xgb_model=path` to xgb.train. |
| 74 | How do you preserve category information? | Use a consistent categorical schema and save as JSON or UBJSON. |
| 75 | How do you return SHAP values? | Call `booster.predict(matrix, pred_contribs=True)`. |
| 76 | How do you verify contribution additivity? | Sum each row including its bias and compare to the raw margin. |
| 77 | How do you attach ranking groups? | Pass sorted qid values into XGBRanker.fit. |
| 78 | How do you request a 90th percentile fit? | Set `objective="reg:quantileerror", quantile_alpha=.9`. |
| 79 | How do you tune a pipeline stage named model? | Address nested settings such as `model__max_depth`. |
| 80 | How do you reject extra API fields? | Use a Pydantic schema with `extra="forbid"`. |

## Scenarios (20)

| # | Question | Answer |
|---:|---|---|
| 81 | Training loss falls while validation loss rises. What next? | Check leakage and increase regularization or stop earlier. |
| 82 | Both curves are poor at ten rounds. What next? | Inspect ongoing progress before increasing the round budget or depth. |
| 83 | A small dataset trains faster on CPU. Why? | GPU setup and transfer can dominate short jobs. |
| 84 | An unknown contract arrives. What happens? | The service returns 422 until an approved schema supports it. |
| 85 | A feature is sometimes explicitly zero. Why avoid blind CSR conversion? | Implicit sparse entries can become missing during conversion. |
| 86 | The first binary stump never splits. What do you inspect? | Child Hessian sums, gamma and candidate values. |
| 87 | A rare-event classifier achieves 97% accuracy. Is it useful? | Compare with an always-negative predictor and inspect minority recall. |
| 88 | The selected threshold increases test errors. What should change? | Report the result and validate the policy on new data before adoption. |
| 89 | Ranking examples from a query appear in both splits. What is wrong? | Group leakage can inflate results. Split by query. |
| 90 | Training takes too much RAM. What can help? | Reduce bins, thread concurrency and depth, then evaluate external memory. |
| 91 | An important feature has little permutation impact. Why? | Correlated predictors may substitute for it. |
| 92 | Predictions change after deployment. What do you compare first? | Artifact version, feature order, transformations, category mapping and iteration range. |
| 93 | A loaded model fails its hash check. What should startup do? | Fail closed and restore a trusted, version-matched bundle. |
| 94 | You need an increasing relationship. What option helps? | Apply a positive monotone constraint and verify ordered predictions. |
| 95 | Two fields must never interact. What do you use? | Define disjoint permitted interaction groups and check paths. |
| 96 | A customer has no event before study end. How do you label it? | Use right censoring with the last observed time and positive infinity. |
| 97 | Your training set is chronological. Which split is appropriate? | Use earlier records to forecast later ones and prevent future feature leakage. |
| 98 | A new release slows prediction. What should you measure? | Compare p50 and p95 under the same concurrency and batch size. |
| 99 | The model predicts a low probability despite one positive feature. How do you explain it? | Inspect the baseline and all signed contributions on the margin scale. |
| 100 | The business wants more reliable probabilities. What do you validate? | Calibration on representative held-out folds, log loss and reliability by group. |

## Advanced (20)

| # | Question | Answer |
|---:|---|---|
| 101 | Why is the quadratic surrogate separable by leaf? | Each observation enters one region and its derivatives are fixed during that round. |
| 102 | Why are mean residuals a special case? | With unit Hessian and no penalties, negative summed gradients divided by row count equal mean residuals. |
| 103 | How does changing the loss scale affect regularization? | It rescales derivatives relative to fixed penalties and minimum Hessian requirements. |
| 104 | Why can pseudo-Huber produce extreme first steps? | Large initial errors give very small curvature. Initialize centrally and bound the update. |
| 105 | Why does the full multiclass Hessian couple labels? | The same softmax denominator contributes derivatives across scores. |
| 106 | What distinguishes approximate and histogram sketches? | Approx can rebuild weighted cuts per tree. Hist reuses a global candidate grid. |
| 107 | How does histogram subtraction save work? | Construct one child explicitly and subtract its totals from the parent. |
| 108 | What makes sparse split scanning efficient? | Scan observed entries and infer missing statistics by subtraction. |
| 109 | Why can two implementations choose equivalent training partitions but differ later? | Midpoint and observed-value cuts can route new values inside a training gap differently. |
| 110 | Why can gradient sampling focus on difficult rows? | Its priority grows with regularized derivative magnitude. |
| 111 | How can dropout change later learning? | Omitting earlier trees changes the gradients that train the next correction. |
| 112 | Why is a quantile prediction different from a confidence interval? | It estimates a conditional outcome percentile rather than uncertainty in an estimated parameter. |
| 113 | What can go wrong with independent quantile fits? | Estimated lower and upper quantiles may cross. |
| 114 | What is the difference between multilabel and multiclass prediction? | Multilabel permits simultaneous positives. Multiclass selects among mutually exclusive labels. |
| 115 | How does pairwise ranking differ from regression? | It compares items within queries instead of optimizing absolute target distances. |
| 116 | Why do native and wrapper predictions sometimes disagree after early stopping? | A native booster may retain and evaluate additional patience rounds. |
| 117 | Why preserve configuration alongside a checkpoint? | A model file alone cannot restore every training, preprocessing and stopping choice. |
| 118 | What does a SHAP baseline represent? | The reference contribution before individual feature effects are added on the selected output scale. |
| 119 | How do distributed workers cooperate on splits? | Workers aggregate local gradient statistics to score common candidates. |
| 120 | How can a stable input distribution hide concept drift? | The outcome conditional on the same features can change. Delayed labels reveal that shift. |

## Practice

Pick one question per section. Explain it using a project result, identify a failure case and write one automated check.
