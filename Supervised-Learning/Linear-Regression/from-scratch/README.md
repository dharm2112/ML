# From-Scratch Implementation (Gradient Descent)

This directory contains a manual, beginner-friendly implementation of **Simple Linear Regression** using **NumPy** and **Gradient Descent**—without using `scikit-learn`.

## What It Demonstrates

- Initializing model parameters (`slope` and `intercept`).
- Computing predictions $\hat{y} = b_0 + b_1 x$.
- Tracking the Mean Squared Error (MSE) cost at every epoch (`loss_history_`).
- Computing gradients analytically and updating parameters iteratively.
- Validating inputs (non-empty arrays, matching lengths, finite numbers).

## How to Run

From the `Linear-Regression/` directory:

```bash
python from-scratch/linear_regression.py
```

## Dependencies

- `numpy`
