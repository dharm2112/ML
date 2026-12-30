# 12 Visualization

**Goal** — Interpret contours, weights, convergence and PCA.

![Distributions, responsibilities, ellipses and convergence](../../outputs/visualizations/em.png)

Start with the **top row**. Dashed curves show each weighted density. Their heights add to the black mixture curve. Divide one dashed height by the black height to obtain its share in the bar plot. Each bar sums to one.

The **bottom row** uses 600 two-dimensional observations. Ellipse semiaxes are twice the square roots of the covariance eigenvalues. Their directions follow the eigenvectors. These are equal-density contours for individual components. They do not mark a hard boundary. The line at right tracks the mean log density after each EM update.

Compare the [decision maps](../../outputs/visualizations/boundaries.png) with the [AIC and BIC curves](../../outputs/visualizations/criteria.png). First ask whether the fitted shapes follow the data. Then check how much added flexibility improves the penalized criteria.

![Customer confidence, transaction density and digits in PCA space](../../outputs/visualizations/projects.png)

The three panels use different encodings. Customer color is maximum posterior, transaction height is log density and image color is the most likely component. The digits fit used 20 coordinates even though only two appear here.

**Exercise.** Locate two nearby points in the digits projection with different colors. Which omitted coordinates might explain their separation?

[Previous lesson](../11_Real_World_Projects/README.md) · [Module guide](../../README.md) · [Next lesson](../13_Production_ML/README.md)
