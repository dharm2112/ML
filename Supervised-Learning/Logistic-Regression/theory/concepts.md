# Logistic Regression — Theory, Intuition & Mathematics

## 1. What is Logistic Regression?

**Logistic Regression** is a supervised machine learning algorithm used for **classification** (predicting discrete categories rather than continuous numbers). It predicts the probability $P(y = 1 \mid x) \in (0, 1)$ that an input belongs to a particular class.

Common examples:
- **Email** $\rightarrow$ Spam (`1`) or Not Spam (`0`)
- **Student** $\rightarrow$ Pass (`1`) or Fail (`0`)
- **Transaction** $\rightarrow$ Fraud (`1`) or Genuine (`0`)
- **Patient** $\rightarrow$ Disease (`1`) or No Disease (`0`)

### Linear Regression vs. Logistic Regression

| Linear Regression | Logistic Regression |
| :--- | :--- |
| Predicts continuous values (e.g., `75.5` marks) | Predicts class probabilities (e.g., `0.90` probability of Pass) |
| Output can be any real number $(-\infty, +\infty)$ | Output is bounded in $(0, 1)$ |
| Used for regression | Used for classification |
| Minimizes Mean Squared Error (MSE) | Minimizes Binary Cross-Entropy (Log Loss) |

---

## 2. Why Can't We Use Linear Regression Directly?

Linear Regression outputs $z = b_0 + b_1 x$, which is unbounded and can produce invalid probabilities like `-0.3` or `1.4`. Furthermore, extreme outliers can tilt the regression line and shift the $0.5$ crossing point drastically.

We need a smooth, monotonic S-shaped function that maps any real number $z \in (-\infty, +\infty)$ into $(0, 1)$: the **Sigmoid Function**.

---

## 3. The Sigmoid Function

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Where:
- $z = b_0 + b_1 x_1 + \cdots + b_n x_n$ is the linear score (logit)
- $e \approx 2.71828$ is Euler's number
- $\sigma(z) \in (0, 1)$ is the predicted probability $P(y = 1 \mid x)$

| Linear Score ($z$) | $\sigma(z)$ | Interpretation |
| :---: | :---: | :--- |
| $-5$ | `0.0067` | Strong Class 0 |
| $-2$ | `0.1192` | Likely Class 0 |
| $0$ | `0.5000` | Decision boundary |
| $+2$ | `0.8808` | Likely Class 1 |
| $+5$ | `0.9933` | Strong Class 1 |

Key property of the derivative (used in Gradient Descent):

$$\sigma'(z) = \sigma(z)\big(1 - \sigma(z)\big)$$

---

## 4. Decision Boundary & Classification Threshold

Given $p = P(y = 1 \mid x) = \sigma(z)$ and a threshold $\tau$ (default $\tau = 0.5$):

$$\hat{y} = \begin{cases} 1 & \text{if } p \ge \tau \\ 0 & \text{if } p < \tau \end{cases}$$

When $\tau = 0.5$, $\sigma(z) = 0.5 \iff z = 0 \iff b_0 + b_1 x_1 + \cdots + b_n x_n = 0$.
For one feature, the decision boundary is the point $x = -b_0 / b_1$. In $n$ dimensions, it is a **hyperplane**, which is why Logistic Regression is called a **linear classifier**.

**Adjusting the Threshold**:
- **Lower threshold** (e.g., $\tau = 0.3$): Increases **Recall** (fewer False Negatives), may decrease **Precision** (more False Positives). Useful in disease screening or fraud detection.
- **Higher threshold** (e.g., $\tau = 0.7$): Increases **Precision** (fewer False Positives), may decrease **Recall**. Useful in spam filtering where false positives are costly.

---

## 5. Odds, Log Odds (Logit), and Odds Ratio

- **Probability**: $p = P(y = 1) \in [0, 1]$
- **Odds**: Ratio of event probability to non-event probability:

$$\text{Odds} = \frac{p}{1 - p} \in [0, \infty)$$

- **Log Odds (Logit)**: Natural logarithm of the odds:

$$\text{logit}(p) = \log\left(\frac{p}{1 - p}\right) \in (-\infty, +\infty)$$

Starting from $p = \frac{1}{1 + e^{-z}}$, rearranging yields:

$$\log\left(\frac{p}{1 - p}\right) = z = b_0 + b_1 x_1 + \cdots + b_n x_n$$

**Coefficient Interpretation**:
- $b_j$: A 1-unit increase in $x_j$ changes the **log odds** by $b_j$ (holding other features fixed).
- $e^{b_j}$: The **Odds Ratio** — a 1-unit increase in $x_j$ multiplies the **odds** by $e^{b_j}$.

---

## 6. Maximum Likelihood Estimation (MLE) & Log Loss

For a dataset of $m$ independent observations $(x_i, y_i)$ with $y_i \in \{0, 1\}$ and $p_i = \sigma(z_i)$, the likelihood of observing the labels is:

$$L(\mathbf{b}) = \prod_{i=1}^{m} p_i^{y_i} (1 - p_i)^{1 - y_i}$$

Maximizing the log-likelihood is equivalent to minimizing the **Negative Log-Likelihood**, known as **Binary Cross-Entropy (Log Loss)**:

$$\mathcal{L}(\mathbf{b}) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \log(p_i) + (1 - y_i) \log(1 - p_i) \right]$$

Log Loss heavily penalizes **confident wrong predictions** (e.g., predicting $p = 0.01$ when $y = 1$ gives $-\log(0.01) \approx 4.605$) while rewarding confident correct predictions ($p = 0.99 \implies 0.010$).

---

## 7. Gradient Descent Optimization

Unlike OLS Linear Regression, Logistic Regression has **no closed-form solution**. We minimize Log Loss iteratively using **Gradient Descent** (or quasi-Newton solvers like `lbfgs`):

$$\frac{\partial \mathcal{L}}{\partial b_j} = \frac{1}{m} \sum_{i=1}^{m} (p_i - y_i) x_{ij}, \qquad \frac{\partial \mathcal{L}}{\partial b_0} = \frac{1}{m} \sum_{i=1}^{m} (p_i - y_i)$$

Update rule with learning rate $\alpha$:

$$b_j := b_j - \alpha \frac{\partial \mathcal{L}}{\partial b_j}$$

Because Binary Cross-Entropy is **convex** in $\mathbf{b}$, Gradient Descent is guaranteed to converge to the global minimum (for an appropriate learning rate).

---

## 8. Regularization (L1 and L2)

To prevent overfitting and large weights (especially with correlated or high-dimensional features):

- **L2 Regularization (Ridge, default in Scikit-learn)**:
  $$\mathcal{L}_{L2} = \mathcal{L} + \frac{\lambda}{2m} \sum_{j=1}^{n} b_j^2$$
  Shrinks weights smoothly toward zero without eliminating them.
- **L1 Regularization (Lasso)**:
  $$\mathcal{L}_{L1} = \mathcal{L} + \frac{\lambda}{m} \sum_{j=1}^{n} |b_j|$$
  Drives irrelevant feature weights to **exact zero** (feature selection).

In Scikit-learn, `C` is the **inverse regularization strength** ($C = 1/\lambda$):
- **Smaller `C`** $\rightarrow$ **stronger regularization** (simpler model, smaller weights).
- **Larger `C`** $\rightarrow$ **weaker regularization** (fits training data more closely).

---

## 9. Multiclass Logistic Regression

For $K > 2$ classes:
1. **One-vs-Rest (OvR)**: Trains $K$ separate binary classifiers (class $k$ vs. all others) and picks the class with the highest score.
2. **Multinomial Logistic Regression (Softmax)**: Computes scores $z_1, \dots, z_K$ simultaneously and normalizes via **Softmax** so probabilities sum to 1:

$$P(y = k \mid x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

---

## 10. Key Assumptions & When to Use

| Assumption | Meaning |
| :--- | :--- |
| Categorical target | Binary (`0`/`1`) or discrete classes |
| Independent observations | Samples are not correlated/repeated |
| Linearity in log odds | Features have a linear relationship with $\log\left(\frac{p}{1-p}\right)$ |
| Low multicollinearity | Features should not be excessively correlated |
| Sufficient sample size | Enough examples per class and per feature |

*Note*: Logistic Regression does **not** require normally distributed features or residuals.

---

## 11. Quick Quiz & Answers

1. **What does Logistic Regression model as a linear combination of features?** $\rightarrow$ **Log odds**
2. **If probability is 0.8, what are the odds?** $\rightarrow$ $0.8 / (1 - 0.8) = \mathbf{4}$
3. **What happens when we decrease `C` in Scikit-learn `LogisticRegression`?** $\rightarrow$ **Regularization becomes stronger**
4. **Which loss function is commonly used for binary Logistic Regression?** $\rightarrow$ **Binary Cross-Entropy (Log Loss)**
5. **Which function is used for multiclass probability outputs that sum to 1?** $\rightarrow$ **Softmax**
