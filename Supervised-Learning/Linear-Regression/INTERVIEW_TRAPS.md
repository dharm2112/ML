# Linear regression · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](from-scratch/linear_regression.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Can two different coefficient vectors fit every training row equally well?

Yes. Suppose x₂ = 2x₁. Both (4, 0) and (0, 2) predict 4x₁. Least squares fixes the fitted values on the training design, but the individual coefficients are unidentified. A minimum-norm solver picks one solution.

**Follow-up** Would the models agree on (1, 0)? They predict 4 and 0. The training relation has broken.

## 2. Can test R² be negative even with an intercept?

Yes. For targets [1, 3] and predictions [0, 0], squared error totals 10. Predicting the test mean of 2 would cost 2. R² = 1 − 10/2 = −4. A fitted intercept only guarantees the usual nonnegative training R² for ordinary least squares with varying targets.

**Follow-up** What if every target is 2? The denominator is zero. Check how the scoring function handles constant targets.

## 3. Do residuals summing to zero prove the relationship is linear?

With an unpenalized intercept, the least-squares optimum already forces the training residual sum to zero. For x = [−1, 0, 1] and y = x², the fitted line is flat at 2/3. Residuals [1/3, −2/3, 1/3] sum to zero despite obvious curvature.

**Follow-up** What plot exposes the issue? Plot residuals against x. The fitted values alone are constant here.

## 4. Will changing metres to centimetres change an ordinary least-squares prediction?

For an unconstrained full-rank fit, multiplying a feature by 100 divides its coefficient by 100. A slope of 3 per metre becomes .03 per centimetre. The fitted contribution at two metres stays 6.

**Follow-up** Why might gradient descent behave differently? The rescaled feature changes curvature and the range of stable learning rates.

## 5. Does a zero slope rule out predictive information?

No. If x is symmetric around zero and y = x², positive and negative contributions to covariance cancel. The best linear slope is zero even though knowing x determines y exactly.

**Follow-up** How would you test this? Compare a quadratic feature against the straight-line model on held-out observations.

## Further reading

- [Ordinary least squares and collinearity](https://scikit-learn.org/stable/modules/linear_model.html)
- [R² and constant targets](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html)
