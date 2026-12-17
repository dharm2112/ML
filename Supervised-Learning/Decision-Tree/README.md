# Decision Trees

Trace a prediction from the root to a leaf, then see how split criteria and pruning change the tree.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/Decision-Tree
python -m pip install -r production/requirements.txt
python examples/manual_calculations.py
```

Run the remaining commands from `Supervised-Learning/Decision-Tree`.

## Core idea

A **Decision Tree** learns a sequence of if/else questions that partitions data into increasingly homogeneous groups. A classification leaf predicts a class and class proportions. A regression leaf predicts a number. Training chooses splits greedily by reducing impurity, then limits complexity through stopping rules or pruning.

For a parent node containing n observations, the basic split calculation uses the weighted impurity reduction.

$$\Delta I=I(\text{parent})-\frac{n_L}{n}I(L)-\frac{n_R}{n}I(R)$$

Choose the split with the largest reduction that satisfies the stopping rules. This module explains **why that calculation works**, implements it in NumPy, applies scikit-learn, and carries a mixed-data project through training, evaluation, saving, inference, explanation and batch monitoring.

## Learning path

Start with [theory](theory/concepts.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

Use the 19 topics below to move from hand calculations to a working classifier or regressor.

| Topic | Reading | Runnable practice |
| :--- | :--- | :--- |
| 1. Introduction, applications, benefits and limitations | [Concepts §1](theory/concepts.md#1-introduction) | [Scratch demo](from-scratch/decision_tree.py) |
| 2. Roots, nodes, branches, leaves, depth and traversal | [Concepts §2](theory/concepts.md#2-tree-structure) | [Complete Iris tree](outputs/visualizations/iris_tree.png) |
| 3. Features, thresholds, binary/multiway splits, greedy recursion | [Concepts §3](theory/concepts.md#3-how-decisions-are-made) | [Split search](from-scratch/decision_tree.py) |
| 4. Entropy, Gini and classification error | [Concepts §4](theory/concepts.md#4-classification-impurity) | [Manual calculations](examples/manual_calculations.py) |
| 5. Information gain, weighted children, best feature | [Concepts §5](theory/concepts.md#5-information-gain) | [Worked examples](theory/worked_examples.md) |
| 6. Gini reduction and criterion comparison | [Concepts §6](theory/concepts.md#6-gini-based-splitting) | [Gini/entropy comparison](examples/practical_projects.py) |
| 7. Regression, MSE/MAE, mean/median leaves | [Concepts §7](theory/concepts.md#7-regression-trees) | [Housing regression](examples/practical_projects.py) |
| 8. Growth, depth, leaf/sample limits, impurity thresholds | [Concepts §8](theory/concepts.md#8-growth-and-stopping) | [Scratch stopping tests](production/tests/test_scratch.py) |
| 9. Overfitting, underfitting, bias/variance, learning curves | [Concepts §9](theory/concepts.md#9-overfitting-and-underfitting) | [Plot generator](outputs/visualizations/generate_plots.py) |
| 10. Pre/post-pruning, cost complexity, weakest links, alpha CV | [Concepts §10](theory/concepts.md#10-pruning) | [Pruning experiment](examples/pruning.py) |
| 11. Numeric/categorical/ordinal data, missingness, imbalance | [Concepts §11](theory/concepts.md#11-handling-data) | [Preprocessing](production/src/preprocessing.py) |
| 12. Importances, interpretability, multi-output, instability | [Concepts §12](theory/concepts.md#12-advanced-concepts) | [Advanced experiments](examples/advanced_concepts.py) |
| 13. Mathematical derivations and complexity | [Concepts §13](theory/concepts.md#13-mathematics-and-complexity) | [Worked examples](theory/worked_examples.md) |
| 14. NumPy classifier, regressor and tree visualization | [From scratch](from-scratch/README.md) | [Implementation](from-scratch/decision_tree.py) |
| 15. Scikit-learn APIs and hyperparameters | [Scikit-learn](sklearn/README.md) | [API tour](sklearn/decision_tree.py) |
| 16. Classification/regression metrics, CV and optimization | [Concepts §16](theory/concepts.md#16-evaluation-and-optimization) | [Projects](examples/practical_projects.py) |
| 17. Iris, Breast Cancer, loan, churn, housing and baselines | [Dataset guide](datasets/README.md) | [Five projects](examples/practical_projects.py) |
| 18. Pipeline, persistence, schema, drift and explanations | [Production guide](production/README.md) | [Production source](production/src/) |
| 19. Interviews, numerical questions, coding and MCQs | [Interview preparation](theory/interview_questions.md) | [Worked examples](theory/worked_examples.md) |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/) | Complete concept guide, numerical derivations and interview preparation |
| [from-scratch/](from-scratch/) | Dense NumPy classification/regression trees and ASCII visualization |
| [sklearn/](sklearn/) | Library API tour and exported tree rules |
| [examples/](examples/) | Manual calculations, five projects, pruning and advanced experiments |
| [datasets/](datasets/) | Offline synthetic loan/churn data, housing CSVs, reproducible generator |
| [outputs/](outputs/) | Actual metrics, test predictions, monitoring report, tree text and six plots |
| [production/](production/) | Mixed-data pipeline, training/evaluation/inference, monitoring and tests |

## Examples and visualizations

```bash
python from-scratch/decision_tree.py
python sklearn/decision_tree.py
python examples/practical_projects.py
python examples/pruning.py
python examples/advanced_concepts.py
python outputs/visualizations/generate_plots.py
```

Follow one flower through the Iris tree. Compare shallow and deep trees, then inspect which branches pruning removes.

![Complete depth-limited Iris decision tree](outputs/visualizations/iris_tree.png)

![Shallow, medium and unrestricted boundaries](outputs/visualizations/decision_boundaries.png)

![Cost-complexity pruning](outputs/visualizations/pruning.png)

The [outputs guide](outputs/README.md) also links depth comparison, learning-curve and regression plots.

## Production and testing

Follow the [production guide](production/README.md) for configuration and input requirements. Train the model before evaluation and prediction.

```bash
cd production
python -m src.train
python -m src.evaluate
python -m src.predict
python -m src.monitor
python -m pytest -q
cd ..
```

All datasets are local or bundled with scikit-learn. No downloads are needed after installing dependencies. The CSVs are included. `python datasets/generate_data.py` regenerates only the synthetic loan/churn fixtures with seed 42. Train before loading the Git-ignored Joblib model. Run tests from `production` so the local `src` imports resolve.

### Limitations

The NumPy implementation handles numeric splits. The library examples cover pruning, weighting, categorical preprocessing and multiple outputs. Loan and churn labels are synthetic. The monitoring example uses heuristic batch alerts.

## Interview preparation

Open [Interview traps](INTERVIEW_TRAPS.md) for five questions with worked answers and follow-ups. Try this one first.

> Can every possible first split have zero gain even though a perfect tree exists?

Continue with the [module interview questions](theory/interview_questions.md).

## References

- [Decision-tree splitting, pruning and practical limitations](https://scikit-learn.org/stable/modules/tree.html)
- [Interpreting held-out permutation scores](https://scikit-learn.org/stable/modules/permutation_importance.html)

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
