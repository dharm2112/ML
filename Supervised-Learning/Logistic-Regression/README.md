# Logistic Regression

Estimate the probability of passing an exam and see how the decision threshold affects which predictions count as passes.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/Logistic-Regression
python -m pip install -r production/requirements.txt matplotlib
python examples/basic_example.py
```

Run the remaining commands from `Supervised-Learning/Logistic-Regression`.

## Core idea

For binary classification, the feature weights determine the log odds. The sigmoid maps this score to a probability estimate.

$$z=b_0+b_1x_1+\cdots+b_nx_n=\log\left(\frac{p}{1-p}\right)$$

$$P(y=1\mid x)=\frac{1}{1+e^{-z}}$$

Holding other inputs fixed, a one-unit increase in feature $x_j$ multiplies the odds by $e^{b_j}$. Adjust the threshold to balance precision and recall. Check calibration separately. Smaller values of `C` increase regularization strength. The multiclass example uses softmax.

## Learning path

Start with [theory](theory/concepts.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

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

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/) | Complete `concepts.md` covering sigmoid, odds/log-odds, MLE, log loss, gradient descent, regularization, multiclass softmax, assumptions, and quiz |
| [from-scratch/](from-scratch/) | Pure NumPy sigmoid, odds/log-odds helpers, and Gradient Descent Logistic Regression |
| [sklearn/](sklearn/) | Scikit-learn binary & multiclass Logistic Regression with `Pipeline` and `GridSearchCV` |
| [examples/](examples/) | Focused scripts for the 3 practical tasks (manual sigmoid, probability/odds/log-odds, threshold & full evaluation) |
| [datasets/](datasets/) | Student Exam Pass/Fail & Breast Cancer style classification CSVs + schema `README.md` |
| [outputs/](outputs/) | Saved `metrics.json`, `expected_predictions.csv`, and `visualizations/` (`.png` charts) |
| [production/](production/) | Modular ML `Pipeline` project with `pytest` tests and serialized `.joblib` bundle |

## Examples and visualizations

```bash
python from-scratch/logistic_regression.py
python sklearn/logistic_regression.py
python examples/practical_tasks.py
python examples/threshold_analysis.py
python outputs/visualizations/generate_plots.py
```

Compare [the sigmoid and log loss](outputs/visualizations/sigmoid_and_log_loss.png) with the threshold analysis. Use validation data to select a threshold before measuring final performance on held-out rows.

![Threshold and roc](outputs/visualizations/threshold_and_roc.png)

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

## Interview preparation

Open [Interview traps](INTERVIEW_TRAPS.md) for five questions with worked answers and follow-ups. Try this one first.

> If a coefficient is log 2, does the probability double?

## References

- [LogisticRegression and inverse penalty strength](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Decision thresholds and validation](https://scikit-learn.org/stable/modules/classification_threshold.html)

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
