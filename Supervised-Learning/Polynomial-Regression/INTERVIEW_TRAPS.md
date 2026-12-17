# Polynomial regression · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](examples/degree_comparison.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Can higher degree increase training error?

For exact unregularized least squares on the same rows with nested features, the old solution remains available by setting new coefficients to zero. Minimum training SSE cannot increase. A larger error suggests regularization, changed data or numerical problems.

**Follow-up** Does the guarantee apply to validation error? No. Additional terms can fit noise.

## 2. Will degree two always learn an interaction?

Only if the design contains the cross term. For two variables a complete quadratic basis includes x₁, x₂, x₁², x₁x₂ and x₂². Expanding each column separately omits x₁x₂.

**Follow-up** How many terms does this repository’s scratch implementation create for one input at degree two? Two feature columns, x and x², before the intercept.

## 3. Can two perfect fits disagree just beyond the data?

At x = 0, 1, 2 the functions x and x + x(x−1)(x−2) agree. At x = 3 they predict 3 and 9. Matching the observed points does not constrain the higher-degree term outside them.

**Follow-up** How do you test extrapolation? Reserve the largest x values when deployment will extend beyond the training range.

## 4. Should the bias column and fitted intercept both be enabled?

A column of ones duplicates the intercept. The unregularized design becomes rank deficient even though a solver may still produce predictions. Use `include_bias=False` with a fitted intercept in a typical sklearn pipeline.

**Follow-up** What happens when you standardize a constant column? Centering turns it into zeros, which supply no intercept.

## 5. Does standardizing before expansion make all resulting columns standardized?

No. If standardized z takes values −1 and 1 equally often, z² is always 1. Its mean is 1 and variance is zero. Different powers can have very different scales.

**Follow-up** Why does this matter for Ridge? The penalty acts on coefficients in the chosen basis. Fit any learned scaling within each training fold.

## Further reading

- [Polynomial and spline interpolation](https://scikit-learn.org/stable/auto_examples/linear_model/plot_polynomial_interpolation.html)
- [Preprocessing and leakage](https://scikit-learn.org/stable/common_pitfalls.html)
