# Lasso Regression (L1 Regularization) — Theory & Concepts

## 1. What Is Lasso Regression?

**Lasso** stands for **Least Absolute Shrinkage and Selection Operator**. It modifies Linear Regression by adding the **absolute values** of feature coefficients to the loss function:

$$J(\beta) = \text{MSE} + \lambda \sum_{j=1}^{p} |\beta_j|$$

Where:
- $\text{MSE} = \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2$
- $\lambda$ (`alpha` in Scikit-learn) = regularization strength
- $\beta_j$ = coefficient of feature $j$ (intercept $\beta_0$ is not penalized)

---

## 2. Automatic Feature Selection

Suppose our unregularized model learns:
$$y = 5 + 10x_1 + 20x_2 + 100x_3$$

After Lasso regularization, it might become:
$$y = 5 + 8x_1 + 15x_2 + 0x_3$$

Because $\beta_3 = 0$, feature $x_3$ is completely eliminated from predictions.

### Geometric Intuition (L1 Diamond)

In 2D coefficient space $(\beta_1, \beta_2)$, the L1 constraint $|\beta_1| + |\beta_2| \le t$ forms a **diamond** with sharp corners on the coordinate axes. The elliptical MSE contours frequently intersect the diamond at a corner—setting one or more coefficients to **exactly zero**.

---

## 3. Coordinate Descent & Soft-Thresholding

Because $|\beta_j|$ is not differentiable at $\beta_j = 0$, Lasso is commonly solved using **Coordinate Descent** rather than standard Gradient Descent or a closed-form matrix inverse.

At each step for feature $j$ (with standardized features $X_s$):

1. Compute the partial residual excluding feature $j$:
   $$r_j = y - \hat{y} + \beta_j X_{s,j}$$
2. Compute the correlation term:
   $$\rho_j = \frac{1}{n} X_{s,j}^T r_j$$
3. Apply the **soft-thresholding operator** $S(\rho_j, \lambda)$:
   $$\beta_j \leftarrow \frac{S(\rho_j, \lambda)}{\frac{1}{n} \|X_{s,j}\|_2^2}, \quad S(z, \gamma) = \text{sign}(z) \max(|z| - \gamma, 0)$$

When $|\rho_j| \le \gamma$, $\beta_j$ becomes **exact `0.0`**.

---

## 4. When to Use Lasso vs. Ridge

| Aspect | Ridge (L2) | Lasso (L1) |
| :--- | :--- | :--- |
| Penalty | $\lambda \sum \beta_j^2$ | $\lambda \sum |\beta_j|$ |
| Zeroes out coefficients? | Generally no | **Yes** (sparse models) |
| Feature selection | No | **Yes** |
| Correlated features | Distributes weights | May pick one and zero others |
| Best when | Most features are useful | Many features are irrelevant |

---

## 5. Important Practical Notes

- **Always scale features** (`StandardScaler`) inside a `Pipeline` before applying Lasso.
- **Avoid `Lasso(alpha=0)`**: Use `LinearRegression` for unregularized OLS.
- **Tune `alpha` with `GridSearchCV`**: Keep the test set completely separate until final evaluation.
