# Linear Regression – Theory and Concepts

## 1. What is Linear Regression?

Linear Regression is a supervised learning algorithm used to predict continuous numerical values.
It finds a mathematical relationship between input variables (features) and an output variable (target).

Examples:

- Predicting house prices.
- Predicting salary based on experience.
- Predicting sales based on advertising expenditure.
- Predicting temperature.
- Predicting student marks based on study hours.

---

## 2. Understanding the Basic Intuition

Imagine that you have information about students and their study hours, and you want to predict their exam scores.

| Study Hours ($X$) | Exam Score ($Y$) |
| :--- | :--- |
| 1 | 30 |
| 2 | 40 |
| 3 | 50 |
| 4 | 60 |
| 5 | 70 |

As study hours increase, exam scores also increase.
Linear Regression tries to find the best-fitting straight line that represents this relationship.
The line can then be used to predict the score of a student who studies for 6 hours.

---

## 3. Mathematical Equation

For **Simple Linear Regression**:

$$\hat{y} = b_0 + b_1 x$$

Where:

- $x$: Independent variable (input feature).
- $\hat{y}$: Predicted dependent variable (target).
- $b_0$: Intercept (the predicted value of $Y$ when $X = 0$).
- $b_1$: Slope or coefficient (the amount by which $\hat{y}$ changes when $X$ increases by 1 unit).

For example:

$$\hat{y} = 20 + 10x$$

If a student studies for 5 hours:

$$\hat{y} = 20 + 10(5) = 70$$

The predicted score is 70.

---

## 4. Types of Linear Regression

### Simple Linear Regression

Uses one independent variable:

$$\hat{y} = b_0 + b_1 x$$

Example: Predicting salary using years of experience.

### Multiple Linear Regression

Uses two or more independent variables:

$$\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \cdots + b_n x_n$$

Example: Predicting house prices using area, number of bedrooms, location score, and property age.

---

## 5. How Does Linear Regression Work?

1. Collect the dataset.
2. Identify input features and target values.
3. Prepare and clean the data.
4. Choose a linear model.
5. Train the model to learn its coefficients ($b_0, b_1, \dots$).
6. Predict output values.
7. Calculate prediction errors (residuals).
8. Evaluate the model using regression metrics.

---

## 6. How Does the Model Find the Best Line?

Linear Regression commonly uses **Ordinary Least Squares (OLS)**.
OLS finds the coefficients that minimize the sum of squared residuals.

A **residual** is the difference between the actual value and the predicted value:

$$e_i = y_i - \hat{y}_i$$

The objective is to minimize the Sum of Squared Errors (SSE):

$$SSE = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

### Why Square the Error?

- Negative and positive errors do not cancel each other out.
- Large errors receive greater penalties than small errors.
- Squared error is smooth and differentiable, making optimization mathematically convenient.

---

## 7. Cost Function

A commonly used cost function is **Mean Squared Error (MSE)**:

$$J(b_0, b_1) = MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

Where:

- $n$: Number of observations.
- $y_i$: Actual target value.
- $\hat{y}_i$: Predicted target value.

A lower MSE indicates smaller squared prediction errors on the evaluated dataset.

---

## 8. Gradient Descent

Gradient Descent is an iterative optimization algorithm used to update model parameters to minimize the cost function.

The parameter update rules are:

$$b_0 = b_0 - \alpha \frac{\partial J}{\partial b_0}$$

$$b_1 = b_1 - \alpha \frac{\partial J}{\partial b_1}$$

Where:

- $\alpha$: Learning rate (step size).
- $J$: Cost function (MSE).

For MSE with $\hat{y}_i = b_0 + b_1 x_i$:

$$\frac{\partial J}{\partial b_0} = -\frac{2}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)$$

$$\frac{\partial J}{\partial b_1} = -\frac{2}{n} \sum_{i=1}^{n} x_i (y_i - \hat{y}_i)$$

The model repeats these updates until it converges or reaches the maximum number of iterations (epochs).

---

## 9. Closed-Form Solution

For Simple Linear Regression, the exact OLS slope and intercept can be computed directly:

$$b_1 = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n} (x_i - \bar{x})^2}$$

$$b_0 = \bar{y} - b_1 \bar{x}$$

For Multiple Linear Regression in matrix form (Normal Equation):

$$\beta = (X^T X)^{-1} X^T y$$

When $(X^T X)$ is singular (not invertible) or numerical stability is a concern, use the Moore-Penrose pseudoinverse or a numerically stable least-squares solver (such as SVD/QR decomposition, which Scikit-learn uses internally).

---

## 10. Assumptions of Linear Regression

1. **Linearity**: The expected relationship between features and target is linear in the model parameters.
2. **Independence**: Observations and errors are independent of each other.
3. **Homoscedasticity**: Error variance is approximately constant across all fitted values.
4. **Normality of errors**: Residuals are approximately normally distributed (important for statistical inference in small samples).
5. **No perfect multicollinearity**: Features should not have exact linear dependencies for unique coefficient estimation.

---

## 11. Evaluation Metrics

### Mean Absolute Error (MAE)

$$MAE = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

Measures average absolute prediction error in the target's original units.

### Mean Squared Error (MSE)

$$MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

Penalizes larger errors more heavily.

### Root Mean Squared Error (RMSE)

$$RMSE = \sqrt{MSE}$$

Expresses squared error back in the same units as the target variable.

### R-squared ($R^2$)

$$R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

Measures how much variance in the target is explained by the model relative to predicting the target mean. Note that $R^2$ can be negative on test data if the model performs worse than predicting a constant mean.

---

## 12. Advantages

- Simple to understand and implement.
- Fast to train and predict.
- Easy to interpret (coefficients directly show feature impact).
- Provides a strong baseline model.
- Works well when relationships are approximately linear.

---

## 13. Limitations

- Cannot naturally capture complex nonlinear relationships without feature engineering.
- Sensitive to outliers (due to squared error penalty).
- Multicollinearity can make coefficients unstable.
- Performance depends heavily on data quality.
- Extrapolation far beyond the training range can be unreliable.

---

## 14. When to Use Linear Regression

Use it when:

- The target variable is continuous.
- A linear relationship is reasonable.
- Model interpretability matters.
- You need a fast, reliable baseline model.

Avoid relying on it alone when the underlying relationship is strongly nonlinear or when data violates key assumptions without remediation.

---

## 15. Real-World Applications

- House price prediction.
- Sales forecasting.
- Salary estimation.
- Demand forecasting.
- Business trend analysis.
- Financial modeling.
