# K-Nearest Neighbors (KNN)

Use nearby observations to predict a class or a number. Explore how distance, scaling and neighborhood size affect the answer.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/KNN
python -m pip install -r production/requirements.txt
python examples/distance_metrics.py
```

Run the remaining commands from `Supervised-Learning/KNN`.

## Core idea

KNN is a **supervised, non-parametric, lazy learning algorithm**: store the training examples, find the K closest examples to a new input, then vote for a class or average a numerical target. Its simplicity makes it a useful baseline and a good way to understand distance, scaling, and the bias–variance trade-off.

For a neighborhood $N_K(x)$, uniform classification predicts the most frequent label; uniform regression predicts $\hat y(x)=\frac{1}{K}\sum_{i\in N_K(x)}y_i$. Distance weighting gives nearer examples more influence. There are no gradient updates or learned coefficients.

## Learning path

Start with [theory](theory/concepts.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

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

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/) | Numbered learning guide and interview preparation |
| [from-scratch/](from-scratch/) | NumPy distances, classifier, regressor, deterministic tie rules |
| [sklearn/](sklearn/) | Minimal library API tour |
| [examples/](examples/) | Distance/scaling exercises, complete projects, advanced experiments |
| [datasets/](datasets/) | Offline housing CSVs and dataset provenance |
| [outputs/](outputs/) | Generated test metrics, predictions and three visualizations |
| [production/](production/) | Modular preprocessing, tuning, evaluation, inference, tests |

## Examples and visualizations

```bash
python from-scratch/knn.py
python sklearn/knn.py
python examples/practical_projects.py
python examples/advanced_concepts.py
python outputs/visualizations/generate_plots.py
```

Compare the decision boundaries for several values of K, then check validation error before choosing a neighborhood size.

![Decision boundaries for small, medium and large K](outputs/visualizations/decision_boundaries.png)

![Validation error across K](outputs/visualizations/choosing_k.png)

![Uniform and distance-weighted regression](outputs/visualizations/regression.png)

See the [output guide](outputs/README.md) for saved results and figures.

## Production and testing

Follow the [production guide](production/README.md) for configuration and input requirements. Train the model before evaluation and prediction.

```bash
cd production
python -m src.train
python -m src.evaluate
python -m src.predict
python -m pytest -q
cd ..
```

All examples run offline after dependency installation. Seeds and splits are fixed. Timing and minor floating-point results depend on hardware and library versions. Generated model files are ignored by Git. Train before running evaluation or inference.

### Limitations

KNN retains training data and prediction can be slow. Irrelevant features can distort distances. A weighted average stays within the range of the neighboring targets. The medical and housing exercises use educational data. See the [production limitations](production/README.md#limitations-and-operational-checks).

## Interview preparation

Open [Interview traps](INTERVIEW_TRAPS.md) for five questions with worked answers and follow-ups. Try this one first.

> Can an odd k still give a tie?

Continue with the [module interview questions](theory/interview_questions.md).

## References

- [Nearest-neighbor search and distance weighting](https://scikit-learn.org/stable/modules/neighbors.html)
- [KNeighborsClassifier and equal-distance ties](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
