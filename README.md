# ML — Machine Learning Algorithms: From Scratch, Scikit-learn & Production Implementations

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![Tests: pytest](https://img.shields.io/badge/Tests-pytest-green.svg)](https://docs.pytest.org/)

Machine Learning Algorithms: From Scratch, Scikit-learn & Production Implementations.

This repository is a hands-on machine learning workspace and engineering portfolio. Completed modules combine **mathematical theory**, **NumPy implementations**, **scikit-learn workflows**, **visualizations**, and **modular pipelines** verified with automated `pytest` tests.

**[Start with the Supervised Learning guide](Supervised-Learning/README.md)** to explore all 16 models in the recommended order, with links to each model’s README and interview questions.

**[Explore Unsupervised Learning](Unsupervised-Learning/README.md)** starting with [K-Means](Unsupervised-Learning/K-Means/README.md), then study [Hierarchical Clustering](Unsupervised-Learning/Hierarchical-Clustering/README.md), [DBSCAN](Unsupervised-Learning/DBSCAN/README.md), [OPTICS](Unsupervised-Learning/OPTICS/README.md), [HDBSCAN](Unsupervised-Learning/HDBSCAN/README.md) and [Gaussian Mixture Models](Unsupervised-Learning/GMM/README.md).

---

## Table of Contents

- [About This Repository](#about-this-repository)
- [Who Is This Repository For?](#who-is-this-repository-for)
- [Complete Learning Roadmap](#complete-learning-roadmap)
- [Repository Navigation](#repository-navigation)
- [What Will You Find Inside Each Topic?](#what-will-you-find-inside-each-topic)
- [How to Use This Repository](#how-to-use-this-repository)
- [Recommended Learning Sequence](#recommended-learning-sequence)
- [Technologies Used](#technologies-used)
- [How New Content Is Added](#how-new-content-is-added)
- [Current Progress and Upcoming Topics](#current-progress-and-upcoming-topics)
- [Contribution Guidelines](#contribution-guidelines)
- [License and Acknowledgements](#license-and-acknowledgements)

---

## About This Repository

Understanding Machine Learning requires more than calling `.fit()` and `.predict()`. This repository exists to build deep intuition alongside real-world software engineering habits by implementing each algorithm across three complementary layers:

1. **From Scratch (`from-scratch/`)**: Understand the underlying math (loss functions, gradients, closed-form solvers, and coordinate descent) using only Python and NumPy.
2. **Scikit-learn (`sklearn/`)**: Apply industry-standard estimators, `Pipeline`, `StandardScaler`, and `GridSearchCV` cross-validation.
3. **Production (`production/`)**: Package models into modular Python projects with centralized configuration, schema validation, `.joblib` artifact serialization, and `pytest` unit/integration tests.

---

## Who Is This Repository For?

- **Beginners in Machine Learning** looking for clear, step-by-step explanations and runnable examples.
- **College students** studying ML algorithms, mathematical derivations, and regression/regularization theory.
- **Python developers** transitioning from scripting to modular, testable ML codebases.
- **Data Science learners** who want to see how theory connects to Scikit-learn `Pipeline` and cross-validation.
- **ML interview candidates** reviewing core concepts, trade-offs, common pitfalls, and Q&A sheets.
- **Engineers** interested in practical, production-style ML project structure.

---

## Complete Learning Roadmap

### Supervised Learning Modules

| Topic | Focus | Path | Status |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | OLS, Gradient Descent, cost function (MSE), evaluation metrics | [Supervised-Learning/Linear-Regression](Supervised-Learning/Linear-Regression/README.md) | Complete |
| **Polynomial Regression** | Non-linear curve fitting, `PolynomialFeatures`, bias–variance & overfitting | [Supervised-Learning/Polynomial-Regression](Supervised-Learning/Polynomial-Regression/README.md) | Complete |
| **Ridge Regression (L2)** | L2 penalty, coefficient shrinkage, multicollinearity handling, `GridSearchCV` | [Supervised-Learning/Ridge-Regression](Supervised-Learning/Ridge-Regression/README.md) | Complete |
| **Lasso Regression (L1)** | L1 penalty, Coordinate Descent, soft-thresholding, automatic feature selection | [Supervised-Learning/Lasso-Regression](Supervised-Learning/Lasso-Regression/README.md) | Complete |
| **Elastic Net (L1 + L2)** | Combined L1 + L2 penalty, `l1_ratio` tuning, 4-model regularization comparison | [Supervised-Learning/Elastic-Net](Supervised-Learning/Elastic-Net/README.md) | Complete |
| **Logistic Regression** | Binary & multiclass classification, sigmoid, log loss, decision boundaries | [Supervised-Learning/Logistic-Regression](Supervised-Learning/Logistic-Regression/README.md) | Complete |
| **Decision Tree** | Classification & regression, impurity/gain, pruning, mixed-data pipelines and monitoring | [Supervised-Learning/Decision-Tree](Supervised-Learning/Decision-Tree/README.md) | Complete |
| **Random Forest** | Bootstrap, node-level feature sampling, OOB, importance, ten projects and versioned pipelines | [Supervised-Learning/Random-Forest](Supervised-Learning/Random-Forest/README.md) | Complete |
| **Gradient Boosting** | Functional gradients, classic and histogram trees, three projects and a [boosting reference guide](Supervised-Learning/Gradient-Boosting/README.md#boosting-algorithms-and-references) | [Supervised-Learning/Gradient-Boosting](Supervised-Learning/Gradient-Boosting/README.md) | Complete |
| **AdaBoost** | Weighted stumps, SAMME, AdaBoost.R2, four projects and batch inference | [Supervised-Learning/AdaBoost](Supervised-Learning/AdaBoost/README.md) | Complete |
| **XGBoost** | Newton trees from scratch, native and sklearn APIs, four projects and FastAPI inference | [Supervised-Learning/XGBoost](Supervised-Learning/XGBoost/README.md) | Complete |
| **LightGBM** | Histogram trees, GOSS, EFB, four projects and FastAPI inference | [Supervised-Learning/LightGBM](Supervised-Learning/LightGBM/README.md) | Complete |
| **CatBoost** | Ordered boosting, symmetric trees, three projects and FastAPI inference | [Supervised-Learning/CatBoost](Supervised-Learning/CatBoost/README.md) | Complete |
| **Support Vector Machines (SVM)** | Margins, kernels, NumPy optimization, SVR and calibrated classification | [Supervised-Learning/SVM](Supervised-Learning/SVM/README.md) | Complete |
| **K-Nearest Neighbors (KNN)** | Classification & regression, distances, scaling, tuning, NumPy and production pipelines | [Supervised-Learning/KNN](Supervised-Learning/KNN/README.md) | Complete |
| **Naive Bayes** | Five variants, NumPy implementations, text and numeric projects, spam API | [Supervised-Learning/Naive-Bayes](Supervised-Learning/Naive-Bayes/README.md) | Complete |

### Unsupervised Learning

| Category | Path | Status |
| :--- | :--- | :--- |
| **K-Means Clustering** | [Model guide](Unsupervised-Learning/K-Means/README.md) · [Interview traps](Unsupervised-Learning/K-Means/INTERVIEW_TRAPS.md) · [Learning order](Unsupervised-Learning/README.md) | Complete |
| **Hierarchical Clustering** | [Model guide](Unsupervised-Learning/Hierarchical-Clustering/README.md) · [Interview traps](Unsupervised-Learning/Hierarchical-Clustering/INTERVIEW_TRAPS.md) · [Learning order](Unsupervised-Learning/README.md) | Complete |
| **DBSCAN** | [Model guide](Unsupervised-Learning/DBSCAN/README.md) · [Interview traps](Unsupervised-Learning/DBSCAN/INTERVIEW_TRAPS.md) · [Learning order](Unsupervised-Learning/README.md) | Complete |
| **OPTICS** | [Model guide](Unsupervised-Learning/OPTICS/README.md) · [Interview traps](Unsupervised-Learning/OPTICS/INTERVIEW_TRAPS.md) · [Learning order](Unsupervised-Learning/README.md) | Complete |
| **HDBSCAN** | [Model guide](Unsupervised-Learning/HDBSCAN/README.md) · [Interview traps](Unsupervised-Learning/HDBSCAN/INTERVIEW_TRAPS.md) · [Learning order](Unsupervised-Learning/README.md) | Complete |
| **Gaussian Mixture Models (GMM)** | [Model guide](Unsupervised-Learning/GMM/README.md) · [Interview traps](Unsupervised-Learning/GMM/INTERVIEW_TRAPS.md) · [Learning order](Unsupervised-Learning/README.md) | Complete |

### Cross-Cutting Engineering & ML Topics (Included in Completed Modules)

Rather than separating fundamentals into isolated scripts, these core practices are built directly into each completed module:

- **Data Preprocessing & Leak-Free Scaling**: Feature validation, `StandardScaler`, and `PolynomialFeatures` inside `Pipeline` — see [Ridge preprocessing.py](Supervised-Learning/Ridge-Regression/production/src/preprocessing.py) and [Polynomial preprocessing.py](Supervised-Learning/Polynomial-Regression/production/src/preprocessing.py).
- **Model Evaluation**: MAE, MSE, RMSE, and $R^2$ scoring with JSON/CSV output tracking — see [Lasso evaluate.py](Supervised-Learning/Lasso-Regression/production/src/evaluate.py).
- **Model Optimization & Cross-Validation**: K-fold `GridSearchCV` for degree selection and `(alpha, l1_ratio)` tuning — see [Elastic Net train.py](Supervised-Learning/Elastic-Net/production/src/train.py).
- **Practical Comparison Project**: Side-by-side House Price Prediction comparison of Linear, Ridge, Lasso, and Elastic Net — see [model_comparison.py](Supervised-Learning/Elastic-Net/examples/model_comparison.py).

---

## Repository Navigation

```text
ML/
├── README.md                          # Main landing page and learning guide
├── LICENSE                            # MIT License
├── .gitignore                         # Python, environment, cache, and artifact ignore rules
├── Supervised-Learning/               # Supervised ML algorithm modules
│   ├── Linear-Regression/             # Complete module (theory, from-scratch, sklearn, production)
│   ├── Polynomial-Regression/         # Complete module
│   ├── Ridge-Regression/              # Complete module
│   ├── Lasso-Regression/              # Complete module
│   ├── Elastic-Net/                   # Complete module
│   ├── Logistic-Regression/           # Complete module (theory, from-scratch, sklearn, production)
│   ├── Decision-Tree/                 # Complete module (splitting, pruning, mixed-data pipelines)
│   ├── Random-Forest/                 # Complete module (bootstrap, OOB, inspection, production)
│   ├── Gradient-Boosting/             # 22 lessons, three projects and a churn API
│   ├── AdaBoost/                      # 24 lessons, four projects and batch inference
│   ├── XGBoost/                       # 25 lessons, four projects and FastAPI
│   ├── LightGBM/                      # 28 lessons, four projects and FastAPI
│   ├── CatBoost/                      # 12 lessons, three projects and FastAPI
│   ├── SVM/                           # Complete module (classification, SVR and novelty detection)
│   ├── KNN/                           # Complete module (classification & regression)
│   └── Naive-Bayes/                   # Five classifiers and three projects
└── Unsupervised-Learning/             # Clustering, dimensionality reduction and anomaly detection
    ├── K-Means/                       # 15 lessons, eight notebooks and three projects
    ├── Hierarchical-Clustering/       # 15 lessons, eight notebooks and three projects
    ├── DBSCAN/                       # 14 lessons, eight notebooks and three projects
    ├── OPTICS/                       # 14 lessons, eight notebooks and three projects
    ├── HDBSCAN/                      # 14 lessons, eight notebooks and three projects
    └── GMM/                          # 15 lessons, eight notebooks and three projects
```

---

## What Will You Find Inside Each Topic?

[Gradient Boosting](Supervised-Learning/Gradient-Boosting/README.md), [XGBoost](Supervised-Learning/XGBoost/README.md) and [Naive Bayes](Supervised-Learning/Naive-Bayes/README.md) follow the seven-part layout below and keep their numbered lessons inside `theory/`.

| Subfolder | Contents |
| :--- | :--- |
| `theory/` | Concept guides or numbered lessons with intuition, mathematical derivations, exercises and interview questions |
| `from-scratch/` | Pure NumPy implementations (Gradient Descent, Normal Equation, Coordinate Descent) + module `README.md` |
| `sklearn/` | Scikit-learn implementations using `Pipeline`, `StandardScaler`, and `GridSearchCV` |
| `examples/` | Minimal, focused scripts (basic usage, degree comparison, feature selection, model comparison) |
| `datasets/` | Self-contained `train.csv`, `test.csv`, `sample_input.csv`, and dataset schema `README.md` |
| `outputs/` | Saved `metrics.json`, `expected_predictions.csv`, and `visualizations/` (`generate_plots.py` + `.png` charts) |
| `production/` | Modular `src/` package (`config.py`, `data_loader.py`, `preprocessing.py`, `train.py`, `evaluate.py`, `predict.py`), `artifacts/`, `requirements.txt`, `pyproject.toml`, and `tests/` (`pytest`) |

---

## How to Use This Repository

### 1. Clone the Repository

```bash
git clone https://github.com/dharm2112/ML.git
cd ML
```

### 2. Open in VS Code

```bash
code .
```

### 3. Create a Virtual Environment and Install Dependencies

```bash
python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```

Install the core packages used across the modules:

```bash
pip install numpy pandas matplotlib scikit-learn joblib pytest
```

Or install per-module production requirements:

```bash
pip install -r Supervised-Learning/Elastic-Net/production/requirements.txt
```

### 4. Navigate and Run a Module

For example, to run the **Elastic Net** module:

```bash
cd Supervised-Learning/Elastic-Net

# From-scratch Coordinate Descent
python from-scratch/elastic_net.py

# Scikit-learn GridSearchCV & 4-model comparison
python sklearn/elastic_net.py

# Examples and visualizations
python examples/basic_example.py
python examples/model_comparison.py
python outputs/visualizations/generate_plots.py
```

### 5. Run the Production Pipeline and Tests

```bash
cd Supervised-Learning/Elastic-Net/production
python -m src.train
python -m src.evaluate
python -m src.predict
pytest -v
```

### 6. Practice Independently

1. Read `theory/concepts.md` first to understand the math and assumptions.
2. Inspect `datasets/train.csv` and build your own baseline before reading `from-scratch/`.
3. Experiment with hyperparameters (`degree`, `alpha`, `l1_ratio`) in `examples/` and observe how `outputs/visualizations/` change.
4. Add new test cases in `production/tests/` to verify edge cases.

---

## Recommended Learning Sequence

Follow the completed modules in order to build concepts progressively:

1. **[Linear Regression](Supervised-Learning/Linear-Regression/README.md)** — Master cost functions (MSE), Gradient Descent, OLS, and regression metrics.
2. **[Polynomial Regression](Supervised-Learning/Polynomial-Regression/README.md)** — Understand non-linear feature expansion, underfitting vs. overfitting, and why scaling matters.
3. **[Ridge Regression (L2)](Supervised-Learning/Ridge-Regression/README.md)** — Learn how L2 penalties shrink weights and stabilize correlated features.
4. **[Lasso Regression (L1)](Supervised-Learning/Lasso-Regression/README.md)** — Learn Coordinate Descent, soft-thresholding, and automatic feature selection.
5. **[Elastic Net (L1 + L2)](Supervised-Learning/Elastic-Net/README.md)** — Combine L1 + L2 penalties, tune `alpha` and `l1_ratio` with `GridSearchCV`, and compare all four models.
6. **[Logistic Regression](Supervised-Learning/Logistic-Regression/README.md)** — Master binary & multiclass classification, sigmoid, odds/log-odds, Log Loss, Gradient Descent, regularization (`C`), and threshold tuning.
7. **[KNN](Supervised-Learning/KNN/README.md)** — Explore distance, scaling and local prediction.
8. **[Decision Trees](Supervised-Learning/Decision-Tree/README.md)** — Learn split criteria and pruning.
9. **[Random Forest](Supervised-Learning/Random-Forest/README.md)** — Combine randomized trees and inspect out-of-bag predictions.
10. **[Support Vector Machines](Supervised-Learning/SVM/README.md)** — Derive the margin, train a linear classifier and explore kernels and regression.
11. **[Naive Bayes](Supervised-Learning/Naive-Bayes/README.md)** — Derive posterior probabilities, compare five likelihood models and build a spam filter.
12. **[Gradient Boosting](Supervised-Learning/Gradient-Boosting/README.md)** — Derive loss gradients, implement sequential tree fitting and deploy a local churn model.
13. **[AdaBoost](Supervised-Learning/AdaBoost/README.md)** — Trace sample weights, implement stumps and compare six ensembles.
14. **[XGBoost](Supervised-Learning/XGBoost/README.md)** — Calculate regularized split gains, train and interpret models, then serve a versioned churn classifier.
15. **[LightGBM](Supervised-Learning/LightGBM/README.md)** — Build histogram trees, rank search results and serve churn predictions.
16. **[CatBoost](Supervised-Learning/CatBoost/README.md)** — Derive ordered category statistics, fit symmetric trees and interpret churn predictions.
17. **[K-Means](Unsupervised-Learning/K-Means/README.md)** — Start unsupervised learning with centroid updates, cluster evaluation and segmentation.
18. **[Hierarchical Clustering](Unsupervised-Learning/Hierarchical-Clustering/README.md)** — Compare five linkage methods, read dendrograms and evaluate nested groups.
19. **[DBSCAN](Unsupervised-Learning/DBSCAN/README.md)** — Follow density-connected groups, choose a neighborhood radius and investigate noise.
20. **[OPTICS](Unsupervised-Learning/OPTICS/README.md)** — Trace reachability, interpret density valleys and compare cluster extraction methods.
21. **[HDBSCAN](Unsupervised-Learning/HDBSCAN/README.md)** — Build a density hierarchy, select stable branches and score new observations.
22. **[Gaussian Mixture Models](Unsupervised-Learning/GMM/README.md)** — Trace EM, compare covariance structures and interpret posterior probabilities.

---

## Technologies Used

- **Language**: Python (`3.12+`)
- **Numerical & Data Processing**: NumPy, Pandas
- **Machine Learning**: Scikit-learn (`LinearRegression`, `PolynomialFeatures`, `Ridge`, `Lasso`, `ElasticNet`, `StandardScaler`, `Pipeline`, `GridSearchCV`, `cross_val_score`)
- **Visualization**: Matplotlib
- **Model Serialization**: Joblib
- **Testing & Packaging**: `pytest`, `pyproject.toml`, `requirements.txt`

---

## How New Content Is Added

This repository grows progressively one algorithm at a time. As each new ML topic is studied, its placeholder folder is expanded with complete theory notes, from-scratch NumPy code, Scikit-learn scripts, datasets, visualizations, and a `pytest`-verified production pipeline.

---

## Current Progress and Upcoming Topics

### Completed (22 Modules)
- [x] Linear Regression
- [x] Polynomial Regression
- [x] Ridge Regression (L2 Regularization)
- [x] Lasso Regression (L1 Regularization)
- [x] Elastic Net (L1 + L2 Regularization)
- [x] Logistic Regression
- [x] K-Nearest Neighbors (KNN)
- [x] Decision Trees
- [x] Random Forest
- [x] Support Vector Machines (SVM)
- [x] Naive Bayes
- [x] Gradient Boosting
- [x] AdaBoost
- [x] XGBoost
- [x] LightGBM
- [x] CatBoost
- [x] K-Means Clustering
- [x] Hierarchical Clustering
- [x] DBSCAN
- [x] OPTICS
- [x] HDBSCAN
- [x] Gaussian Mixture Models (GMM)

### Upcoming / Planned
- [ ] Extra Trees
- [ ] Mean Shift

---

## Contribution Guidelines

Contributions that improve clarity, fix bugs, or expand upcoming modules are welcome:

1. Fork the repository and create a feature branch (`git checkout -b feat/topic-name`).
2. Follow the existing 7-folder module layout (`theory/`, `from-scratch/`, `sklearn/`, `examples/`, `datasets/`, `outputs/`, `production/`).
3. Include unit and end-to-end tests in `production/tests/` and verify `pytest -v` passes.
4. Open a pull request describing what you added and how you tested it.

---

## License and Acknowledgements

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details (`Copyright (c) 2026 dharm2112`).
