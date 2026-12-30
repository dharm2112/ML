# GMM interview traps

## 1. A customer has 99% membership. Is this a typical customer?

Two components contribute 0.000099 and 0.000001. The first wins 99% of the posterior mass. The mixture density is only 0.0001. Compare log density with a representative reference distribution in the same units.

**Follow-up.** Which method supports screening? Use score_samples and calibrate the alert threshold separately.

## 2. Does spherical covariance make GMM equivalent to K-Means?

Spherical components may have unequal variances and weights. To recover nearest-center hard decisions, require equal weights and a shared spherical covariance. EM still uses fractional assignments at finite variance.

**Follow-up.** What changes as that variance approaches zero? Away from ties, responsibility concentrates on the closest center.

## 3. If likelihood increased, did the model improve?

A component can collapse around one observation while the training objective rises. Inspect validation performance, covariance eigenvalues and effective membership counts.

**Follow-up.** What does convergence prove? The stopping rule was met. Another start may score higher.

## 4. Can I plug score(X) directly into BIC?

Scikit-learn averages the row log densities. Multiply by n before applying the penalty. With three full components in two dimensions there are 17 free parameters.

**Follow-up.** Why only two free weights? The third is determined by the sum constraint.

## 5. Are stable fitted weights evidence of stable traffic?

A frozen model keeps the same weights by construction. Track the mean of incoming posterior vectors and the distribution of log densities. In the [drift exercise](outputs/drift.json) membership shares barely change while log density falls sharply.

**Follow-up.** Why align component IDs after a refit? Permuting component indices leaves the mixture density unchanged.

[50 questions](theory/15_Interview_Questions/README.md) · [Module guide](README.md)
