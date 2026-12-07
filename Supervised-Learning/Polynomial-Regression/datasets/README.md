# Datasets

This folder contains the **Employee Salary Prediction** datasets used across the Polynomial Regression implementations (`sklearn/`, `from-scratch/`, and `production/`).

## Files

| File | Rows | Columns | Purpose |
| :--- | :---: | :--- | :--- |
| `train.csv` | 15 | `experience_years`, `salary` | Training data for fitting models |
| `test.csv` | 5 | `experience_years`, `salary` | Unseen evaluation data for measuring generalization |
| `sample_input.csv` | 5 | `experience_years` | Inference-only inputs without target labels |

## Data-Generating Process

The synthetic dataset models a non-linear (quadratic) relationship between years of experience and annual salary:

$$\text{salary} \approx 25000 - 10000 \cdot x + 5000 \cdot x^2 + \varepsilon$$

Small realistic noise $\varepsilon$ is included so you can observe:

1. **Underfitting** at degree 1 (Linear Regression cannot capture the curvature).
2. **Good generalization** at degree 2 (matches the underlying quadratic pattern).
3. **Overfitting** at high degrees (e.g., degree 10), where the model memorizes training noise and degrades on `test.csv`.
