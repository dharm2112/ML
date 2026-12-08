# Elastic Net Regression (L1 + L2) — Theory & Concepts

## 1. Mathematical Formulation

Elastic Net combines the L1 penalty from Lasso and the L2 penalty from Ridge:

$$J(\beta) = \frac{1}{2n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \left[ \rho \sum_{j=1}^{p} |\beta_j| + \frac{1 - \rho}{2} \sum_{j=1}^{p} \beta_j^2 \right]$$

Where:
- $\alpha \ge 0$ (`alpha`) controls total regularization strength.
- $\rho \in [0, 1]$ (`l1_ratio`) controls the L1/L2 balance.

### Understanding `l1_ratio`

| `l1_ratio` | Behavior |
| :---: | :--- |
| `0` | Pure L2 (Ridge-like; prefer `Ridge` directly in Scikit-learn) |
| `0.2` | Mostly Ridge |
| `0.5` | Balanced L1 + L2 mixture |
| `0.8` | Mostly Lasso |
| `1` | Pure L1 (Lasso-like) |

---

## 2. Coordinate Descent Update

With standardized features $X_s$ and centered target $y_c$:

$$\beta_j \leftarrow \frac{S\left(\frac{1}{n} X_{s,j}^T r_j,\ \alpha \rho\right)}{\frac{1}{n}\|X_{s,j}\|_2^2 + \alpha(1 - \rho)}$$

Where $S(z, \gamma) = \text{sign}(z)\max(|z| - \gamma, 0)$ is the soft-thresholding operator:
- The numerator ($\alpha \rho$) provides **L1 sparsity** (exact zeros).
- The denominator ($\alpha (1 - \rho)$) provides **L2 shrinkage** (stability for correlated features).

---

## 3. Ridge vs. Lasso vs. Elastic Net

| Feature | Ridge | Lasso | Elastic Net |
| :--- | :--- | :--- | :--- |
| **Regularization** | L2 | L1 | L1 + L2 |
| **Penalty** | Squared ($\sum \beta_j^2$) | Absolute ($\sum |\beta_j|$) | Both |
| **Shrinks coefficients** | Yes | Yes | Yes |
| **Coefficient becomes zero** | Generally no | Yes | Yes |
| **Feature selection** | No automatic elimination | Yes | Yes |
| **Correlated features** | Distributes weights | May select one | Handles groups better |
| **Main use** | Reduce overfitting | Feature selection | Both |

---

## 4. Choosing Between Algorithms

| Situation | Recommended Starting Point |
| :--- | :--- |
| Most features are useful | Ridge |
| Many features are irrelevant | Lasso |
| Many correlated features | Ridge or Elastic Net |
| Need feature selection + shrinkage | Elastic Net |
| Polynomial model is overfitting | Ridge or Elastic Net |

Always compare models using cross-validation (`GridSearchCV` inside a `Pipeline`).

---

## 5. Final Revision Sheet

| Concept | Remember |
| :--- | :--- |
| **Regularization** | Controls model complexity by penalizing large weights |
| **Overfitting** | Model learns training noise; low train error, high test error |
| **Ridge** | L2 penalty; shrinks coefficients toward zero |
| **Lasso** | L1 penalty; can set coefficients to exact zero |
| **Elastic Net** | Combines L1 + L2 penalties |
| **StandardScaler** | Makes features comparable; fit only on training data |
| **GridSearchCV** | Tunes `alpha` and `l1_ratio` via cross-validation |
| **Pipeline** | Prevents data leakage and simplifies production inference |

---

## 6. Quick Self-Check Answers

1. **Which regularization can make coefficients exactly zero?** Lasso (and Elastic Net with `l1_ratio > 0`).
2. **What happens when Ridge `alpha` becomes very large?** Coefficients generally shrink more (risk of underfitting).
3. **Which algorithm combines L1 and L2?** Elastic Net.
4. **Where should `StandardScaler` be fitted?** On training data only, then `transform()` on test data.
5. **Which technique should you use to tune `alpha`?** `GridSearchCV`.
