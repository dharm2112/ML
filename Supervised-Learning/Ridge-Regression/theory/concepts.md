# Ridge Regression (L2 Regularization) — Theory & Concepts

## 1. Why Do We Need Regularization?

Suppose we train a Linear Regression model to predict house prices from `area`, `bedrooms`, and `age`, and then add many unnecessary or noisy features (e.g., `wall_color`, `door_color`, `random_id`, `decorative_pattern`).

The model may start learning **training noise** instead of meaningful relationships, leading to **overfitting**.

### Underfitting, Good Fit, and Overfitting

| Condition | Meaning | Training Error | Testing Error |
| :--- | :--- | :--- | :--- |
| **Underfitting** | Model is too simple | High | High |
| **Good Fit** | Model learns useful patterns | Low | Low |
| **Overfitting** | Model learns training noise | Very Low | High |

Regularization reduces model complexity by adding a penalty to the loss function, discouraging unnecessarily large feature weights.

---

## 2. Loss Function and Cost Function

In standard Linear Regression, we minimize Mean Squared Error (MSE):

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

Minimizing prediction error alone can produce large, unstable coefficients when features are noisy or correlated. Regularization modifies the objective:

$$\text{New Objective} = \text{Prediction Error} + \text{Penalty}$$

---

## 3. Ridge Regression (L2 Regularization)

Ridge Regression adds the **squared values** of the feature coefficients to the loss function:

$$J(\beta) = \text{MSE} + \lambda \sum_{j=1}^{p} \beta_j^2$$

Where:
- $\text{MSE}$ = prediction error
- $\lambda$ (`alpha` in Scikit-learn) = regularization strength ($\lambda \ge 0$)
- $\beta_j$ = coefficient of feature $j$
- $p$ = number of features (the intercept $\beta_0$ is **not** penalized)

### Intuition with an Example

Suppose Linear Regression learns:
$$y = 5 + 10x_1 + 20x_2 + 100x_3$$

After applying Ridge, the coefficients might shrink toward zero:
$$y = 5 + 8x_1 + 15x_2 + 65x_3$$

- Ridge reduces coefficient magnitudes smoothly.
- Ridge generally does **not** make coefficients exactly zero.
- When features are correlated, Ridge tends to distribute weights across them rather than dropping one.

### Effect of `alpha` ($\lambda$)

| `alpha` | Effect |
| :--- | :--- |
| `0` | No regularization (equivalent to OLS; use `LinearRegression` instead) |
| `0.01` | Very weak regularization |
| `1` | Moderate regularization |
| `10` | Stronger regularization |
| `100` | Very strong regularization (risk of underfitting) |

### Geometric Intuition (L2 Circle)

In 2D coefficient space $(\beta_1, \beta_2)$, the L2 constraint $\beta_1^2 + \beta_2^2 \le t$ forms a **circle** (hypersphere in higher dimensions). Because the boundary is smooth without corners, the MSE contours typically touch the circle off the axes—shrinking coefficients without zeroing them out.

---

## 4. Closed-Form Solution & Gradient Descent

### Closed-Form Normal Equation (with unpenalized intercept)

$$\hat{\beta} = (X^T X + \lambda I')^{-1} X^T y$$

Where $I'$ is the identity matrix with $I'_{0,0} = 0$ so the intercept $\beta_0$ is not penalized. Note that adding $\lambda > 0$ makes $X^T X + \lambda I'$ invertible even when features are collinear!

### Batch Gradient Descent Update

For standardized features $X_s$ and centered/unpenalized intercept:

$$\nabla_{\beta_j} J = -\frac{2}{n} X_{s,j}^T (y - \hat{y}) + 2\lambda \beta_j \quad (j \ge 1)$$
$$\nabla_{\beta_0} J = -\frac{2}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)$$

---

## 5. Why Feature Scaling Is Critical

Consider features on different scales: `area` (1,000–3,500), `bedrooms` (1–5), `location_score` (1–10). Because Ridge penalizes $\sum \beta_j^2$, unscaled features receive unequal penalties purely due to units.

Always apply `StandardScaler`:
$$z = \frac{x - \mu}{\sigma}$$

Fit the scaler **only** on training data (`X_train`), then call `transform()` on `X_test`—best enforced using a Scikit-learn `Pipeline`.

---

## 6. Ridge with Polynomial Regression

Combining `PolynomialFeatures` with `Ridge` controls the exploding weights of high-degree terms ($x^2, x^3, \dots$):

```python
Pipeline([
    ("poly", PolynomialFeatures(degree=3, include_bias=False)),
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=1.0)),
])
```

---

## 7. Interview Q&A

1. **What is Ridge Regression?** Linear Regression with an L2 penalty ($\lambda \sum \beta_j^2$) on feature coefficients.
2. **Can Ridge perform automatic feature selection?** No, it shrinks coefficients toward zero smoothly without generally setting them to exactly zero.
3. **What happens as `alpha` increases?** Coefficients shrink further toward zero, variance decreases, bias increases, and excessive `alpha` causes underfitting.
4. **Why is `StandardScaler` required?** So the L2 penalty treats all features fairly regardless of their measurement units.
5. **How do you choose `alpha`?** Using cross-validation (`GridSearchCV` with `Pipeline`), never by peeking at the test set.
