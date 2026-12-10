# KNN Interview Preparation

## Core and Mathematical Questions

1. **Why lazy?** Training primarily stores examples and optionally builds an index; most predictive work occurs at query time.
2. **Is KNN parametric?** No fixed coefficient vector summarizes the learned mapping; storage grows with training data.
3. **Does K mean classes?** No. It is the number of neighbors consulted for each query.
4. **How do you pick K?** Cross-validate on training data with preprocessing inside folds. Reserve a test set for the final estimate.
5. **Why scale?** Distance is sensitive to units. A feature measured in thousands can dominate one measured in single digits.
6. **Derive weighted regression.** Normalize nonnegative neighbor weights to sum to one and compute their weighted target average. For d=(1,2), y=(10,40), inverse weights=(1,0.5), so prediction=(10+20)/1.5=20.
7. **What happens at zero distance?** Only selected exact matches vote/contribute; average conflicting duplicate targets. Do not divide by zero.
8. **Does odd K remove all ties?** No: three-class votes and weighted totals can tie, as can distances at the neighborhood cutoff.
9. **Complexity?** Brute distances O(nd) per query, plus neighbor selection. Our full-sort version adds O(n log n). Data storage O(nd).
10. **Why does high dimension hurt?** Sparse coverage, noisy coordinates, and weaker relative distance contrast reduce neighborhood usefulness and tree pruning.
11. **Can regression extrapolate?** With nonnegative weights predictions stay within neighbor target extrema.
12. **Are probabilities calibrated?** Vote fractions need not equal reliable event frequencies. Check calibration with validation data.

## Scenario Questions

- **99% accuracy but no rare positives detected:** inspect per-class recall and the confusion matrix; use stratified splits and macro F1. Consider fold-local resampling and validation-tuned decision rules. Distance weights alone may not fix it.
- **Great CV, poor deployment:** check leakage, duplicate entities across splits, preprocessing consistency, feature order, drift and changing label definitions.
- **Prediction becomes slow:** profile preprocessing and neighbor search separately; benchmark exact backends; reduce irrelevant dimensions or training size with validation; consider approximate retrieval if its error trade-off is acceptable.
- **User sends a new column or a numeric string:** reject the schema/type mismatch; do not silently guess the intended feature order or coercion.
- **A feature is missing:** use training-fitted imputation if supported, with a documented missingness policy; don't estimate medians from inference batches.
- **A query is far from all training points:** a nearest neighbor still exists, but may not be relevant. Monitor distances and drift; validate an abstention policy before deploying it.

## Compare Algorithms

| Model | Learning and boundaries | Typical contrast with KNN |
| :--- | :--- | :--- |
| Logistic Regression | Learns linear log-odds coefficients | Faster compact inference; often more interpretable; needs feature transformations for nonlinear patterns |
| Decision Tree | Learns axis-aligned splits | Does not require distance scaling; can overfit without size/depth controls |
| Naive Bayes | Estimates class/feature likelihoods under conditional independence | Compact and fast, often strong for text; imposes a stronger distributional structure |
| SVM | Optimizes margin; kernels allow nonlinear separation | Requires optimization and parameter selection; inference cost depends on support vectors |
| KNN | Local distance-based vote/average | Flexible local boundary, little fitting, retained training data, potentially expensive inference |

No algorithm wins universally. Compare with the same data splits, leakage controls, metrics and latency constraints.

## Coding Exercises with Answer Hints

1. **Implement Euclidean and Manhattan distance.** Subtract feature vectors, then square/sum/square-root or absolute/sum. Test (1,2) versus (4,6): 5 and 7.
2. **Implement multiclass voting.** Find sorted unique labels, sum votes per label, normalize for probabilities, take argmax. State the tie policy.
3. **Implement weighted regression.** Compute inverse distances, handle exact matches first, divide weighted target sum by total weight.
4. **Speed up neighbor selection.** Replace full sort with `argpartition`, then sort selected indices if ordering is required. Explain why cutoff ties need extra work to preserve stable row-order semantics.
5. **Prevent leakage in a grid search.** Place imputer, scaler, optional selector and estimator in a Pipeline passed to GridSearchCV; never scale before splitting.
6. **Write edge-case tests.** Include K=0, K>n, wrong dimensions, NaN, prediction before fit, equal votes and duplicate rows. Reference solutions are in `from-scratch/knn.py` and `production/tests/`.

## MCQs

1. Increasing K usually: A) increases variance B) smooths predictions C) removes scaling needs. **B**: it pools a larger neighborhood, often reducing variance while raising bias.
2. StandardScaler should fit: A) all rows B) test rows C) training folds only. **C**: other choices leak validation/test statistics.
3. Cosine compares: A) direction B) absolute magnitude only C) labels. **A**: nonzero vectors are normalized in the formula.
4. `KNeighborsRegressor.score` is: A) accuracy B) MAE C) R². **C**; request MAE separately.
5. KD-Tree always beats brute force: A) true B) false. **B**: dimension, metric, size and distribution matter.
6. Exact duplicates with targets 10 and 20, inverse-distance regression at that point: A) 0 B) 15 C) infinity. **B**, if both duplicates are in the selected neighborhood.

## Revision Notes

Store → preprocess → measure → select K → vote/average. Scale inside CV. Small K is noise-sensitive; large K may oversmooth. Distances encode assumptions. Odd K is not a universal tie cure. Keep test labels out of selection. Persist preprocessing with the model. Measure memory/latency and monitor distribution shift.
