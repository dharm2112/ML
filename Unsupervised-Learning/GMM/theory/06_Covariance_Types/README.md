# 06 Covariance Types

**Goal** — Connect covariance constraints to decision boundaries.

## Four ways to spend a parameter budget

Let K be the number of components and d the feature count. The last column counts only covariance parameters.

| Type | Matrix | Geometry | Free values |
|---|---|---|---:|
| spherical | vₖ I | One radius scale per component | K |
| diag | diagonal(vₖ) | Separate spread along each feature axis | Kd |
| tied | Σ | Shared orientation and spread | d(d+1)/2 |
| full | Σₖ | Each component can rotate and stretch independently | Kd(d+1)/2 |

For three components and two features these counts are 3, 6, 3 and 9. Tied and spherical cost the same number of parameters here but constrain different shapes.

![Four decision maps](../../outputs/visualizations/boundaries.png)

Background color shows the largest posterior. Thin lines trace equal mixture log density. With a shared covariance the quadratic terms cancel when comparing log scores, giving linear boundaries. Spherical components with unequal variances can still produce curved boundaries.

Computing diagonal or spherical distances takes O(nKd) operations. Full covariance needs roughly O(nKd²) for the quadratic forms and O(Kd³) to factor the matrices. Tied requires one factorization and permits shared whitening.

**Exercise.** Find a tilted cloud on the full panel. Identify which other model can represent its tilt and what restriction that imposes on the other groups.

[Open the notebook](covariance.ipynb)

[Previous lesson](../05_Library_Implementation/README.md) · [Module guide](../../README.md) · [Next lesson](../07_Hyperparameter_Tuning/README.md)
