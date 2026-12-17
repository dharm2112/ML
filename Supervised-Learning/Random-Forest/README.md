# Random Forest

Combine randomized trees and compare class votes, averaged probabilities and out-of-bag predictions.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/Random-Forest
python -m pip install -r production/requirements.txt
python examples/bootstrap_and_voting.py
```

Run the remaining commands from `Supervised-Learning/Random-Forest`.

## Core idea

Each tree trains on a randomized sample and considers a subset of features at a split. Averaging diverse trees can reduce prediction variance for classification and regression.

Our default classifier and scikit-learn use **averaged class probabilities**. the NumPy implementation also exposes hard voting to show how the answers can differ. OOB scores use only trees that omitted a row, and must account for rows with no OOB predictions. Training-wide preprocessing makes OOB less independent than full pipeline cross-validation, so the production workflow uses CV and a held-out test CSV.

## Learning path

Start with [theory](theory/concepts.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

| Section | Reading | Runnable implementation or practice |
| :--- | :--- | :--- |
| 1. Introduction, applications, strengths, limitations | [Concepts §1](theory/concepts.md#1-introduction) | [Library tour](sklearn/random_forest.py) |
| 2. Ensembles, bagging, boosting, stacking, hard/soft voting | [Concepts §2](theory/concepts.md#2-ensemble-learning) | [Comparisons](examples/model_comparison.py) |
| 3. Bootstrap sampling and probabilities | [Concepts §3](theory/concepts.md#3-bootstrap-sampling) | [Manual experiment](examples/bootstrap_and_voting.py) |
| 4. Bagging classifier/regressor and variance reduction | [Concepts §4](theory/concepts.md#4-bagging) | [Bagging comparisons](examples/model_comparison.py) |
| 5. Internal forest workflow | [Concepts §5](theory/concepts.md#5-internal-workflow) | [NumPy forest](from-scratch/random_forest.py) |
| 6. Feature selection at each split and max_features | [Concepts §6](theory/concepts.md#6-random-feature-selection) | [Randomized NumPy tree](from-scratch/tree.py) |
| 7. Hard voting, probability averaging, regression averaging | [Concepts §7](theory/concepts.md#7-voting-and-aggregation) | [Aggregation exercise](examples/bootstrap_and_voting.py) |
| 8. OOB prediction, scoring, coverage and limitations | [Concepts §8](theory/concepts.md#8-out-of-bag-evaluation) | [OOB tests](production/tests/test_scratch.py) |
| 9. Bias, variance, tree correlation and stability | [Concepts §9](theory/concepts.md#9-bias-and-variance) | [Tree-count plot](outputs/visualizations/tree_count.png) |
| 10. Hyperparameters | [Parameter reference](sklearn/README.md#hyperparameters) | [Searches](examples/practical_projects.py) |
| 11. MDI and permutation importance, limitations | [Concepts §11](theory/concepts.md#11-feature-importance) | [Importance plot](outputs/visualizations/feature_importance.png) |
| 12. Binary/multiclass, imbalance, class weights, thresholds | [Concepts §12](theory/concepts.md#12-classification) | [Fraud threshold project](examples/practical_projects.py) |
| 13. Regression, MSE/MAE criteria, extrapolation | [Concepts §13](theory/concepts.md#13-regression) | [Four regression projects](examples/practical_projects.py) |
| 14. Extra Trees, correlated features, feature selection, PDP/ICE, SHAP | [Concepts §14](theory/concepts.md#14-advanced-concepts) | [Advanced example](examples/advanced_concepts.py), [SHAP](production/src/explain.py) |
| 15. Mathematical formulas and numerical examples | [Worked mathematics](theory/worked_examples.md) | [Numerical exercise](examples/bootstrap_and_voting.py) |
| 16. NumPy classifier/regressor, bootstrap, random nodes and OOB | [From scratch](from-scratch/README.md) | [Scratch/library comparison](examples/scratch_comparison.py) |
| 17. Scikit-learn APIs and tree inspection | [Scikit-learn guide](sklearn/README.md) | [API tour](sklearn/random_forest.py) |
| 18. Splits, CV, metrics, tuning and performance | [Concepts §18](theory/concepts.md#18-evaluation-and-optimization) | [Projects](examples/practical_projects.py) |
| 19. All ten projects and requested comparisons | [Project inventory](datasets/README.md) | [Projects](examples/practical_projects.py), [comparisons](examples/model_comparison.py) |
| 20. Pipeline, validation, persistence, latency, monitoring, SHAP, versioning | [Production guide](production/README.md) | [Production source](production/src/) |
| 21. Interviews, numerical questions, coding exercises and MCQs | [Interview guide](theory/interview_questions.md) | [Tests](production/tests/) |

This is a **content completion checklist**, not a claim that the learner has already mastered each topic. Boosting, stacking and XGBoost comparisons are conceptual here; they are not implemented as full algorithms in this Random Forest module.

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/) | 21-section guide, worked mathematics and interview preparation |
| [from-scratch/](from-scratch/) | Pure NumPy randomized trees and forests, including OOB masking |
| [sklearn/](sklearn/) | Classifier/regressor API and inspection tour |
| [examples/](examples/) | Sampling, aggregation, ten projects, six-model comparison, feature selection |
| [datasets/](datasets/) | Offline educational CSVs, synthetic-data generator and provenance |
| [outputs/](outputs/) | Project/production metrics, predictions, metadata, explanations, monitoring and seven plots |
| [production/](production/) | Versioned mixed-data pipeline, prediction, exact small-feature SHAP, monitoring, tests |

## Examples and visualizations

```bash
python from-scratch/random_forest.py
python sklearn/random_forest.py
python examples/practical_projects.py
python examples/model_comparison.py
python examples/advanced_concepts.py
python examples/scratch_comparison.py
python outputs/visualizations/generate_plots.py
```

Compare the individual trees with the forest boundary. Check whether the two importance measures rank the same features first.

![Three independently randomized trees](outputs/visualizations/individual_trees.png)

![Single tree and forest boundaries](outputs/visualizations/decision_boundaries.png)

![Impurity and permutation importance](outputs/visualizations/feature_importance.png)

See the [output guide](outputs/README.md) for tree-count, max-features, PDP/ICE and regression-aggregation figures.

## Production and testing

Follow the [production guide](production/README.md) for configuration and input requirements. Train the model before evaluation and prediction.

```bash
cd production
python -m src.train
python -m src.evaluate
python -m src.predict
python -m src.monitor
python -m src.explain
python -m pytest -q
cd ..
```

Data are bundled or already in the repository, so no downloads are required after dependency installation. Train before loading the Git-ignored model. Run tests from `production` to resolve the local `src` package. SHAP explanations here enumerate all feature coalitions exactly for the small raw schema. They do not require the optional `shap` package.

### Limitations

Loan, churn, credit, fraud, student, sales and crop data are synthetic. Exact SHAP grows exponentially with the feature count, so this example uses a small input schema. Monitoring reports local batch alerts. Scheduling and retraining remain manual.

## Interview preparation

Open [Interview traps](INTERVIEW_TRAPS.md) for five questions with worked answers and follow-ups. Try this one first.

> Can a class win most tree votes but lose the forest prediction?

Continue with the [module interview questions](theory/interview_questions.md).

## References

- [Forest probability aggregation and out-of-bag estimation](https://scikit-learn.org/stable/modules/ensemble.html)
- [Permutation importance and correlated features](https://scikit-learn.org/stable/modules/permutation_importance.html)

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
