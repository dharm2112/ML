# Polynomial Regression — Complete Learning Notes

## 1. What Is Polynomial Regression?

**Polynomial Regression** is a supervised machine learning algorithm used to predict continuous numerical values when the relationship between input features and the target output is **non-linear (curved)**.

### Linear Regression vs. Polynomial Regression

- **Linear Regression** fits a straight line to the data.
- **Polynomial Regression** fits a curved line to the data.

Imagine predicting an employee's salary based on years of experience:

| Experience (Years) | Salary |
| :---: | :---: |
| 1 | 20,000 |
| 2 | 25,000 |
| 3 | 40,000 |
| 4 | 65,000 |
| 5 | 100,000 |

Notice the jump per year is not constant (+5k, +15k, +25k, +35k). A straight line systematically under-predicts at the extremes and over-predicts in the middle. Polynomial Regression captures this acceleration cleanly.

---

## 2. Mathematical Intuition

In **Simple Linear Regression**, we model:

$$\hat{y} = \beta_0 + \beta_1 x$$

Where:
- $\hat{y}$: predicted output
- $\beta_0$: intercept (bias)
- $\beta_1$: coefficient (slope)
- $x$: input feature

In **Polynomial Regression**, we extend the equation with powers of $x$:

- **Degree 2 (Quadratic)**:
  $$\hat{y} = \beta_0 + \beta_1 x + \beta_2 x^2$$
- **Degree 3 (Cubic)**:
  $$\hat{y} = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3$$
- **Degree $d$**:
  $$\hat{y} = \beta_0 + \beta_1 x + \beta_2 x^2 + \cdots + \beta_d x^d$$

The **degree** $d$ controls how flexible (curved) the model can become.

### Multiple Input Features & Interaction Terms

When there are multiple features (e.g., $x_1$ and $x_2$), degree-2 polynomial expansion also creates **interaction terms** ($x_1 x_2$):

$$[x_1, x_2] \xrightarrow{\text{degree}=2} [x_1, x_2, x_1^2, x_1 x_2, x_2^2]$$

In general, for $n$ original features and degree $d$ (including bias), the number of generated features grows combinatorially:

$$\text{Number of features} = \binom{n + d}{d}$$

> **Engineering Insight**: Because of combinatorial growth, high polynomial degrees on datasets with many features can quickly cause memory spikes and severe overfitting.

---

## 3. Understanding Polynomial Degree

| Degree | Name | Behavior |
| :---: | :--- | :--- |
| 1 | Linear | Straight-line relationship |
| 2 | Quadratic | Single bend (U-shaped or inverted U-shaped curve) |
| 3 | Cubic | Up to two bends (S-shaped curves) |
| 4, 5, 6+ | Higher Degree | High flexibility, but rapidly increasing risk of overfitting |

**Important**: A higher degree does **not** always mean better predictions on unseen data.

---

## 4. How Does Polynomial Regression Actually Work?

This is the most important conceptual insight:

> **Polynomial Regression is still Linear Regression under the hood.**

It is **linear in the parameters** ($\beta_0, \beta_1, \beta_2, \dots$), even though it produces a **non-linear curve** with respect to the raw input $x$.

The secret is **Feature Transformation**:

Suppose we have:

| $X$ | $Y$ |
| :---: | :---: |
| 1 | 3 |
| 2 | 7 |
| 3 | 13 |
| 4 | 21 |

Applying a degree-2 transformation $X \rightarrow [X, X^2]$ produces:

| $X$ | $X^2$ | $Y$ |
| :---: | :---: | :---: |
| 1 | 1 | 3 |
| 2 | 4 | 7 |
| 3 | 9 | 13 |
| 4 | 16 | 21 |

Now standard Linear Regression receives two features ($z_1 = x$, $z_2 = x^2$) and learns:

$$\hat{y} = \beta_0 + \beta_1 z_1 + \beta_2 z_2 = \beta_0 + \beta_1 x + \beta_2 x^2$$

### Workflow

```text
Original Dataset (X -> Y)
        │
        ▼
PolynomialFeatures (X -> [X, X², X³, ...])
        │
        ▼
(Optional but recommended) StandardScaler
        │
        ▼
LinearRegression / Ridge (learns β coefficients)
        │
        ▼
Prediction (ŷ)
```

---

## 5. Why Feature Scaling Matters in Polynomial Regression

When $x = 10$ and degree $d = 5$:
- $x = 10$
- $x^2 = 100$
- $x^5 = 100{,}000$

These features span **orders of magnitude**:
1. **Gradient Descent** oscillates or diverges unless the learning rate is tiny, making convergence painfully slow.
2. **Closed-form solvers** suffer from ill-conditioned Vandermonde matrices, amplifying floating-point rounding errors.
3. **Regularization (Ridge / Lasso)** penalizes large coefficients; without scaling, features on smaller scales get unfairly penalized differently from features on huge scales.

**Best practice**: Place `StandardScaler()` between `PolynomialFeatures(include_bias=False)` and `Ridge()`/`LinearRegression()` inside a `Pipeline`.

> **Note on `include_bias=False`**: When using `LinearRegression(fit_intercept=True)` or `Ridge(fit_intercept=True)`, set `PolynomialFeatures(degree=d, include_bias=False)`. Otherwise, `PolynomialFeatures` adds a column of all `1`s that duplicates the model's intercept (and `StandardScaler` turns a constant column into all `0`s).

---

## 6. Important Scikit-learn Functions

| Function / Class | Purpose |
| :--- | :--- |
| `PolynomialFeatures(degree=d, include_bias=False)` | Generates polynomial and interaction features |
| `fit()` | Learns transformation parameters or model coefficients from training data |
| `transform()` | Applies an already-fitted transformation without re-learning parameters |
| `fit_transform()` | Combines `fit()` and `transform()` on training data |
| `StandardScaler()` | Standardizes features to zero mean and unit variance |
| `LinearRegression()` | Fits Ordinary Least Squares regression |
| `Ridge(alpha=...)` | Fits L2-regularized regression to tame high-degree variance |
| `Pipeline([...])` | Chains preprocessing and modeling into a single leak-free estimator |

### Golden Rule for Data Leakage Prevention

```python
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)  # fit + transform on train ONLY
X_test_poly = poly.transform(X_test)        # transform ONLY on test/new data
```

Never call `fit()` or `fit_transform()` on test data. Using a Scikit-learn `Pipeline` enforces this automatically.

---

## 7. Underfitting, Overfitting, and Extrapolation

| Regime | Degree (Illustrative) | Train Error | Test Error | Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| **Underfitting** | 1 | High | High | Model is too simple to capture the curve (high bias) |
| **Good Fit** | 2–3 | Low | Low | Captures true signal without chasing noise |
| **Overfitting** | 10+ | Very Low | Very High | Memorizes noise and oscillates wildly between points (high variance) |

### How to Prevent Overfitting
1. **Select degree via Cross-Validation** (`cross_val_score` or `GridSearchCV`), not by looking at training error alone.
2. **Apply Regularization** (`Ridge` or `Lasso`) to shrink unstable high-degree coefficients.
3. **Collect more training data** so the model has enough evidence to constrain the curve.
4. **Avoid unnecessarily high degrees**—start simple (degree 2 or 3) and justify complexity with validation metrics.

### Extrapolation Warning
Polynomials of degree $\ge 2$ grow as $x^d$ outside the training range. Even a well-fitting degree-3 or degree-4 curve can produce extreme, unrealistic predictions when extrapolating far beyond the observed `min(X)` and `max(X)`. Always validate domain bounds in production.

---

## 8. Production-Level Implementation

In production, wrap all steps in a `Pipeline` and serialize the fitted artifact with `joblib`:

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler()),
    ("regression", Ridge(alpha=1.0)),
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

Advantages of a production `Pipeline`:
- Guarantees identical feature transformation at training and inference time.
- Prevents data leakage during cross-validation.
- Simplifies serialization (one `.joblib` bundle instead of separate scaler/poly/model files).
- Supports hyperparameter tuning (`poly__degree`, `regression__alpha`) via `GridSearchCV`.

---

## 9. Interview Questions & Answers

**Q1. Is Polynomial Regression a linear or non-linear algorithm?**  
It is **linear in its coefficients** ($\beta$), which is why it can be solved using Linear Regression. However, it models a **non-linear relationship** between the raw input $x$ and output $y$.

**Q2. Why do we use `PolynomialFeatures`?**  
To expand raw features into polynomial powers ($x^2, x^3, \dots$) and interaction terms ($x_1 x_2$), enabling a linear estimator to fit curved surfaces.

**Q3. What happens if we increase the polynomial degree?**  
Model flexibility increases: training error decreases, but variance rises. Beyond the optimal degree, the model overfits training noise and test error spikes.

**Q4. Why should you scale features before Ridge/Gradient Descent in Polynomial Regression?**  
Higher powers ($x^4, x^5$) have vastly larger numerical ranges than $x$. Scaling puts all polynomial terms on comparable footing, improving numerical conditioning, gradient descent convergence, and fairness of regularization penalties.

**Q5. Can Polynomial Regression handle multiple input features?**  
Yes. `PolynomialFeatures` generates both powers of each feature and cross-feature interaction terms (e.g., $x_1 x_2$).

**Q6. What is the difference between Linear and Polynomial Regression?**  
Linear Regression fits a hyperplane directly in the original feature space, whereas Polynomial Regression fits a hyperplane in a polynomial-expanded feature space, yielding a curved function in the original space.

---

## 10. Practice Quiz (With Answer Key)

1. **What is the main purpose of `PolynomialFeatures`?**  
   - A) Predict output directly  
   - B) Convert features into polynomial features  
   - C) Calculate model accuracy  
   - D) Split the dataset  
   **Answer**: **B** — It transforms input features into powers and interaction terms.

2. **Polynomial Regression uses which algorithm internally?**  
   - A) Decision Tree  
   - B) KNN  
   - C) Linear Regression  
   - D) K-Means  
   **Answer**: **C** — It applies Linear Regression (or regularized variants like Ridge) on the transformed features.

3. **What is the main risk of using a very high polynomial degree?**  
   - A) Underfitting always  
   - B) Overfitting  
   - C) Missing values  
   - D) Data splitting  
   **Answer**: **B** — Excess flexibility causes the model to memorize noise and fail on unseen data.

4. **Why do we use `transform()` (instead of `fit_transform()`) on test data?**  
   - A) To learn new coefficients  
   - B) To apply the already-fitted transformation  
   - C) To train the model again  
   - D) To calculate $R^2$  
   **Answer**: **B** — Re-fitting on test data leaks test statistics and can break feature alignment.

---

## 11. Next Topic in Your ML Roadmap

**Regularization — Ridge Regression, Lasso Regression, and Elastic Net**: learn how L1 and L2 penalties control coefficient magnitude and prevent overfitting in both Linear and Polynomial Regression.
