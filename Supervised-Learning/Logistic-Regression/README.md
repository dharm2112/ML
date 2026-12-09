# Logistic Regression

Logistic Regression is a **supervised machine learning algorithm used for classification problems**. Rather than predicting a continuous number directly, it models the **log odds** of a class as a linear combination of input features and maps that score through the **sigmoid** (or **softmax**) function to produce calibrated class probabilities in $[0, 1]$:

$$z = b_0 + b_1 x_1 + \cdots + b_n x_n$$

$$P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

$$\log\left(\frac{p}{1 - p}\right) = b_0 + b_1 x_1 + \cdots + b_n x_n$$

---

## Why Logistic Regression?

- **Probabilistic outputs**: Returns well-defined probabilities in $(0, 1)$ instead of unbounded real values like Linear Regression.
- **Interpretable weights**: Each coefficient $b_j$ is the change in **log odds** per unit increase in $x_j$, and $e^{b_j}$ is the **odds ratio**.
- **Flexible decision boundary**: Default threshold is $0.5$, which can be tuned to trade off **Precision** vs. **Recall** based on business cost.
- **Regularization ready**: Supports **L2 (Ridge)** and **L1 (Lasso)** penalties via Scikit-learn's `C` parameter (smaller `C` = stronger regularization).

---

## What You Will Learn

This module covers all concepts from the **Logistic Regression** lesson (Part 1 & Part 2) across three complementary layers:

- **From Scratch** ([`from-scratch/`](from-scratch/)):
  - Manual NumPy `sigmoid(z)` implementation.
  - Probability, odds, and log-odds (`logit`) calculations.
  - Full **Binary Logistic Regression** trained via **Gradient Descent** minimizing **Binary Cross-Entropy (Log Loss)**, with optional L2 regularization.
- **Scikit-learn** ([`sklearn/`](sklearn/)):
  - Simple binary classification (`fit`, `predict`, `predict_proba`, `score`).
  - Breast Cancer classification using a leak-free `Pipeline` (`StandardScaler` + `LogisticRegression`) with `GridSearchCV` tuning over `C` and `penalty`.
  - Multiclass Logistic Regression (Softmax / Multinomial).
- **Production-Oriented** ([`production/`](production/)):
  - Modular `Pipeline` (`StandardScaler` -> `LogisticRegression`), centralized `PipelineConfig`, schema validation, threshold-aware evaluation (Accuracy, Precision, Recall, F1, ROC-AUC, Log Loss, Confusion Matrix), `.joblib` bundle serialization, and `pytest` unit/integration tests.

---

## Repository Structure

| Folder | Purpose |
| :--- | :--- |
| `theory/` | Complete `concepts.md` covering sigmoid, odds/log-odds, MLE, log loss, gradient descent, regularization, multiclass softmax, assumptions, and quiz |
| `from-scratch/` | Pure NumPy sigmoid, odds/log-odds helpers, and Gradient Descent Logistic Regression |
| `sklearn/` | Scikit-learn binary & multiclass Logistic Regression with `Pipeline` and `GridSearchCV` |
| `production/` | Modular ML `Pipeline` project with `pytest` tests and serialized `.joblib` bundle |
| `datasets/` | Student Exam Pass/Fail & Breast Cancer style classification CSVs + schema `README.md` |
| `outputs/` | Saved `metrics.json`, `expected_predictions.csv`, and `visualizations/` (`.png` charts) |
| `examples/` | Focused scripts for the 3 practical tasks (manual sigmoid, probability/odds/log-odds, threshold & full evaluation) |

---

## Getting Started

Navigate to this module:

```bash
cd Supervised-Learning/Logistic-Regression
```

Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn joblib pytest
```

### Run Implementations

- **From Scratch**:

  ```bash
  python from-scratch/logistic_regression.py
  ```

- **Scikit-learn**:

  ```bash
  python sklearn/logistic_regression.py
  ```

- **Examples (Practical Tasks)**:

  ```bash
  python examples/basic_example.py
  python examples/practical_tasks.py
  python examples/threshold_analysis.py
  ```

- **Production Pipeline & Tests**: Follow [production/README.md](production/README.md).

- **Generate Visualizations**:

  ```bash
  python outputs/visualizations/generate_plots.py
  ```
