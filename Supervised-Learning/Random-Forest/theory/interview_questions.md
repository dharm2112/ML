# Random Forest Interview Preparation

## Core Questions

1. **Why a forest rather than a tree?** Averaging diverse trees can reduce variance and improve stability; performance gains are data-dependent.
2. **What is bootstrapping?** Sampling observations with replacement, retaining duplicate draws and omitting others.
3. **Why about 63.2% unique rows?** For n draws from n rows, expected unique fraction=1−(1−1/n)ⁿ→1−e⁻¹.
4. **What makes Random Forest different from ordinary tree bagging?** Fresh random candidate features at each split, in addition to bootstrap row sampling.
5. **Does feature sampling happen once per tree?** Not in the standard Random Forest algorithm; it happens at each split.
6. **Does sklearn use hard majority voting?** Its classifier averages class probabilities then takes argmax. Hard label voting can disagree.
7. **What is OOB?** For each training row, prediction using only trees whose bootstrap sample omitted that row.
8. **Can every row receive OOB predictions with one tree?** No. Count and report coverage; don't invent predictions for uncovered rows.
9. **Is OOB the same as a test set?** No. It reuses training rows through eligible trees and does not solve grouped/time dependence or preprocessing leakage.
10. **Does more trees always improve accuracy?** No. It generally stabilizes predictions at increased time/memory cost; validation accuracy can fluctuate or plateau.
11. **Why reduce tree correlation?** Averaging correlated errors leaves a variance floor; feature randomness can make errors less aligned.
12. **Why not always use one candidate feature?** Too much randomness can weaken each tree; tune the strength/diversity balance.
13. **Is feature scaling necessary?** Usually not for tree partitions. Encoding and missing-data handling are separate needs.
14. **Why can MDI mislead?** Training split usage favors many-threshold/high-cardinality variables and can distribute importance across correlated predictors.
15. **Can a regressor extrapolate?** It averages existing leaf summaries, so it does not extend a learned linear trend beyond observed target ranges.
16. **Are forest probabilities calibrated?** Not automatically. Evaluate calibration using suitable validation data.

## Numerical Questions

- **n=5 bootstrap draws from five rows: omission probability?** 0.8⁵=0.32768; expected unique count=3.3616.
- **Probabilities of class B [0.49,0.49,0.99]: hard versus soft?** Hard chooses A, soft chooses B with mean≈0.656667.
- **Tree predictions [10,20,30]: mean?** 20; weights [0.2,0.3,0.5] would give 23, but unequal weights are not standard RF aggregation.
- **Variance σ²=4, correlation 0.2, ten trees?** 1.12 under the equal-variance/correlation model.
- **d=9,m=3: chance a specified feature is considered?** 1/3, not the probability that it wins a split.
- **OOB counts are zero for ten rows: include them as predictions of class 0?** No; report coverage and handle missing predictions explicitly.

Show the full arithmetic in [worked examples](worked_examples.md).

## Hyperparameter and Scenario Questions

**Training is slow:** profile row/feature count, tree depth/count and preprocessing. Use controlled parallelism at one level, sample smaller training subsets only with validation, and avoid redundant nested workers.

**Inference is slow:** load once, predict in batches, compare fewer/shallower trees and measure quality/latency trade-offs. Training parallelism is not a guarantee of lower single-row serving latency.

**Great OOB but poor future performance:** check drift, group/time leakage, repeated OOB tuning and preprocessing fitted globally. Evaluate the entire pipeline on a realistic holdout.

**Fraud accuracy is 99% but most fraud is missed:** inspect minority recall/precision, class distribution and confusion matrix; evaluate class weights and training-only threshold selection. Accuracy can hide rare-class failure.

**An ID column ranks highly:** investigate leakage and high-cardinality bias, compare held-out permutation importance and remove features unavailable or invalid at prediction time.

**Two correlated features have low individual permutation importance:** they may substitute for one another. Consider grouped/domain-aware analysis rather than concluding neither matters.

**A category appears only in production:** apply a documented unknown policy using the saved encoder, monitor its frequency, and validate predictions. Do not refit encoders on each incoming batch.

**SHAP says income raised the output:** this describes the model relative to the chosen background/game. It does not establish that changing income would cause the real-world outcome to change.

## Compare Models

| Model | Relationship to Random Forest |
| :--- | :--- |
| Decision Tree | One hierarchy, more directly interpretable, often higher variance |
| Bagging | Resamples rows and aggregates; ordinary trees may consider every feature at each node |
| Extra Trees | Adds random threshold selection; commonly trains on all rows by default |
| Gradient Boosting | Sequential additive fitting against a loss signal; learning rate and stage count matter |
| XGBoost | A regularized optimized gradient-boosting implementation; not another name for bagging |
| Logistic Regression | Compact global linear log-odds model; often a strong baseline with suitable features |
| KNN | Local distance-based inference, scaling-sensitive, retains training examples |

The module executes Decision Tree/Bagging/RF/Extra Trees/Logistic/KNN comparisons. Boosting and XGBoost are conceptual comparisons here, with no claim that one family always wins.

## Coding Exercises

1. **Bootstrap and OOB indices:** draw with `rng.integers`; compute complement of unique selected indices; test union/disjointness.
2. **Random node features:** select m distinct candidates every time a node searches a split; record subsets to test node-level diversity.
3. **Class alignment:** map a tree trained on classes [A,C] into global [A,B,C] before averaging probabilities.
4. **Hard versus soft predictions:** implement both, with stable class ties; test the three-tree disagreement example.
5. **OOB aggregation:** maintain sums and counts per row; never use trees that trained on that row; leave uncovered results as NaN.
6. **Regression averaging:** verify the output equals the arithmetic mean of individual tree predictions.
7. **Reproducibility:** ensure repeated fitting with the same integer seed gives identical samples/predictions, while a refit resets old fitted state.
8. **Leakage prevention:** put preprocessing and feature selection inside the CV pipeline; choose thresholds with out-of-fold training predictions.
9. **SHAP validation:** check an additive model with known contributions, then assert baseline+sum(contributions)=prediction for a forest.

Reference code and tests live in `from-scratch/` and `production/tests/`.

## MCQs and Answers

1. Bootstrap sampling uses: A) replacement B) no replacement. **A**.
2. Approximate OOB fraction for n draws from large n: A) 0.632 B) 0.368 C) 1. **B**.
3. Standard RF feature candidates are sampled: A) once globally B) each split C) only at prediction. **B**.
4. Lower tree correlation generally: A) improves variance reduction B) guarantees perfect accuracy. **A**, under comparable tree strength.
5. More trees necessarily eliminate bias: A) true B) false. **B**.
6. Forest OOB requires in these examples: A) bootstrap B) scaling C) one-hot targets. **A**.
7. MDI is causal importance: A) true B) false. **B**.
8. Standard regressor aggregation: A) maximum B) arithmetic mean C) median of trees. **B**.
9. Fit a selector before CV on all labels: A) safe B) leakage. **B**.
10. SHAP values depend on background/dependence assumptions: A) yes B) no. **A**.

## Revision Notes

Bootstrap rows, randomize candidate features per node, train independently, align/average predictions, evaluate with honest splits. More trees stabilize but cost resources. OOB has coverage and preprocessing caveats. Importance and SHAP explain a model, not causality. Tune thresholds on training-only predictions and report minority behavior.
