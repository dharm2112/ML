# K-Nearest Neighbors (KNN)

KNN is a **supervised, non-parametric, lazy learning algorithm**: store the training examples, find the K closest examples to a new input, then vote for a class or average a numerical target. Its simplicity makes it a useful baseline and a good way to understand distance, scaling, and the bias–variance trade-off.

For a neighborhood $N_K(x)$, uniform classification predicts the most frequent label; uniform regression predicts $\hat y(x)=\frac{1}{K}\sum_{i\in N_K(x)}y_i$. Distance weighting gives nearer examples more influence. There are no gradient updates or learned coefficients.

## What You Will Learn

Follow **concept → mathematics → manual example → visualization → NumPy → scikit-learn → evaluation → production → project → interview**. All 14 topics from the learning checklist are mapped below; the directory layout matches the completed regression modules in this repository.

| Topic | Reading | Runnable practice |
| :--- | :--- | :--- |
| 1. Introduction, lazy learning, applications, trade-offs | [Concepts §1](theory/concepts.md#1-introduction) | [NumPy demo](from-scratch/knn.py) |
| 2. Six distance metrics and comparisons | [Concepts §2](theory/concepts.md#2-distance-metrics) | [Distance calculations](examples/distance_metrics.py) |
| 3. Choosing K, bias/variance, elbow, CV | [Concepts §3](theory/concepts.md#3-choosing-k) | [CV curve](outputs/visualizations/generate_plots.py) |
| 4. Binary/multiclass classification, votes, ties | [Concepts §4](theory/concepts.md#4-classification) | [Classifier](from-scratch/knn.py), [boundaries](outputs/visualizations/decision_boundaries.png) |
| 5. Regression and weighted averages | [Concepts §5](theory/concepts.md#5-regression) | [Housing project](examples/practical_projects.py) |
| 6. Standardization, normalization, leakage | [Concepts §6](theory/concepts.md#6-feature-scaling) | [Scaling comparison](examples/distance_metrics.py) |
| 7. Dimensionality, noise, missing data, imbalance, trees | [Concepts §7](theory/concepts.md#7-advanced-concepts) | [Advanced experiments](examples/advanced_concepts.py) |
| 8. Formulas, numerical walkthrough, complexity | [Concepts §8](theory/concepts.md#8-mathematics-and-complexity) | [NumPy implementation](from-scratch/knn.py) |
| 9. From-scratch classifier and regressor | [From scratch](from-scratch/README.md) | [Reference parity tests](production/tests/test_knn.py) |
| 10. Scikit-learn APIs and parameters | [Scikit-learn](sklearn/README.md) | [API tour](sklearn/knn.py) |
| 11. Metrics, CV, grid and randomized searches | [Concepts §11](theory/concepts.md#11-evaluation-and-optimization) | [Projects](examples/practical_projects.py) |
| 12. Iris, Breast Cancer, housing, Logistic comparison | [Datasets](datasets/README.md) | [Projects](examples/practical_projects.py) |
| 13. Reusable pipeline, validation, saving, latency | [Production guide](production/README.md) | [Production source](production/src/) |
| 14. Interview, coding questions, MCQs, revision | [Interview preparation](theory/interview_questions.md) | [Tests](production/tests/) |

## Repository Structure

| Folder | Purpose |
| :--- | :--- |
| `theory/` | Numbered learning guide and interview preparation |
| `from-scratch/` | NumPy distances, classifier, regressor, deterministic tie rules |
| `sklearn/` | Minimal library API tour |
| `examples/` | Distance/scaling exercises, complete projects, advanced experiments |
| `production/` | Modular preprocessing, tuning, evaluation, inference, tests |
| `datasets/` | Offline housing CSVs and dataset provenance |
| `outputs/` | Generated test metrics, predictions and three visualizations |

## Getting Started

Run from `Supervised-Learning/KNN` using Python 3.12+:

```bash
python -m pip install -r production/requirements.txt
python from-scratch/knn.py
python sklearn/knn.py
python examples/distance_metrics.py
python examples/practical_projects.py
python examples/advanced_concepts.py
python outputs/visualizations/generate_plots.py
cd production
python -m src.train
python -m src.evaluate
python -m src.predict
python -m pytest -q
```

All examples run offline after dependency installation. Seeds and splits are fixed; timing and minor floating-point results depend on hardware and library versions. Generated model files are ignored by Git; train before running evaluation or inference.

## Visual Intuition

![Decision boundaries for small, medium and large K](outputs/visualizations/decision_boundaries.png)

![Validation error across K](outputs/visualizations/choosing_k.png)

![Uniform and distance-weighted regression](outputs/visualizations/regression.png)

## Limitations

This is a complete learning module with a production-oriented local example, not a deployed service. KNN retains training data, can predict slowly, is sensitive to irrelevant features, and does not extrapolate regression targets beyond neighboring target values. Medical and housing datasets here are educational examples, not validated decision systems. See the [production limitations](production/README.md#limitations-and-operational-checks).
