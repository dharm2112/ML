# 04 From Scratch

**Goal** — Check NumPy EM against reference results.

Run `python from-scratch/em.py` from the [module root](../../README.md). Keep the [source](../../from-scratch/em.py) beside the hand calculation.

| Stage | Where to pause | Invariant |
|---|---|---|
| 1. Scalar distribution | gaussian | Positive variance and unit area |
| 2. Multivariate geometry | log_pdf | Cholesky factor times its transpose recovers covariance |
| 3. Density | exp(log_pdf) | Matches a multivariate normal PDF |
| 4. E-step | expectation | Every row sums to one |
| 5. M-step | maximize | Effective counts total n |
| 6. EM loop | Mixture.fit | History starts before the first update |
| 7. Assignments | predict_proba and predict | Hard labels equal row maxima indices |
| 8. Plot | [visualize.py](../../from-scratch/visualize.py) | Ellipse axes follow covariance eigenvectors |

The default start samples distinct row indices and copies the global covariance to each component. A Cholesky solve avoids forming the precision matrix. Summing joint probabilities in log space avoids dividing two underflowed values. An effectively empty component raises an error so you can try another seed.

**Practice.** Set steps to 1 and observe the convergence flag. Restore 300 and compare the final objective. The example implements one full-covariance start per fit. The library supports the other constraints and automatic restarts.

[Open the notebook](convergence.ipynb)

[Previous lesson](../03_Mathematics/README.md) · [Module guide](../../README.md) · [Next lesson](../05_Library_Implementation/README.md)
