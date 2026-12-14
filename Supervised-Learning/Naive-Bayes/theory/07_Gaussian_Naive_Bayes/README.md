# 7 · Gaussian Naive Bayes

For continuous measurements such as petal length, an exact value has zero probability under a continuous distribution. Compare **densities** at the observation. A narrow bell curve can have density above one. Its total area remains one.

Within each class and feature, estimate the mean μ by averaging values. Estimate variance v by averaging squared deviations from μ, dividing by the class count for maximum likelihood. The standard deviation is √v in the original units.

$$f(x\mid c)=\frac{1}{\sqrt{2\pi v_c}}\exp\left(-\frac{(x-\mu_c)^2}{2v_c}\right).$$

For classes [1,3] and [4,6], means are 2 and 5 and both variances are 1. At x = 3 the densities are 0.2420 and 0.0540. Equal priors give the first class about 81.8%. For several features, sum the log densities and add the log prior once.

![Fitted Iris densities](../../outputs/visualizations/gaussian.png)

A constant feature gives division by zero. GaussianNB adds `var_smoothing` times the largest overall feature variance to every class variance. Our NumPy implementation also handles a fully constant matrix. Inspect outliers, skew and overlapping peaks within each class before relying on a single bell curve.

## Try it yourself

Run [the Iris demo](../../sklearn/nb_demo.py). Change var_smoothing from 1e-9 to 0.1 and check the narrowest curve’s estimated variance.

[Module guide](../../README.md) · [Next lesson](../08_Multinomial_Naive_Bayes/README.md)
