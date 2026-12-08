# Ridge Regression — From Scratch (NumPy)

Pure Python + NumPy implementation of **Ridge Regression (L2 Regularization)** with:

- Feature standardization (`scale_features=True`)
- Unpenalized intercept $\beta_0$
- **Closed-form Normal Equation**: $\left(\frac{1}{n}X^T X + \alpha I'\right)\theta = \frac{1}{n}X^T y$
- **Batch Gradient Descent** minimizing $\text{MSE} + \alpha \sum_{j=1}^p \beta_j^2$

## Run

```bash
python from-scratch/ridge_regression.py
```
