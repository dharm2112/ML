# 03 Mathematics

**Goal** — Derive both updates and reproduce the four-point fit.

## Gaussian density

For a scalar with variance $\sigma^2>0$,

$$f(x)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right).$$

In d dimensions let $\delta=x-\mu$.

$$\mathcal N(x\mid\mu,\Sigma)=\frac{\exp(-\delta^\top\Sigma^{-1}\delta/2)}{(2\pi)^{d/2}|\Sigma|^{1/2}}.$$

The determinant measures volume scaling. The inverse covariance (precision) weights displacements. The quadratic form is squared Mahalanobis distance. For diagonal variances 4 and 1 a displacement (2,0) costs 1 while (0,2) costs 4. Off-diagonal covariance can rotate equal-density contours.

## From mixture likelihood to EM

$$p(x_i)=\sum_{k=1}^K\pi_k f_k(x_i),\qquad \ell=\sum_i\log p(x_i),\qquad \pi_k\ge0,\quad\sum_k\pi_k=1.$$

The log encloses a sum, coupling the components. Introduce an indicator for the hidden source. The joint density for row i and source k is $\pi_k f_k(x_i)$. Divide by its sum across sources using Bayes' rule to get the expected indicator.

$$\gamma_{ik}=\frac{\pi_k f_k(x_i)}{\sum_j\pi_j f_j(x_i)}.$$

Hold these responsibilities fixed. Replacing each hidden indicator in the complete-data log-likelihood by its expectation gives

$$Q=\sum_{ik}\gamma_{ik}[\log\pi_k+\log f_k(x_i)].$$

Write $N_k=\sum_i\gamma_{ik}$. Differentiating the weight terms with a multiplier for the sum constraint gives $N_k/\pi_k=\lambda$. Summing gives $\lambda=n$. Differentiating the quadratic with respect to the mean leaves a weighted residual sum of zero.

$$\pi_k'=N_k/n,\qquad \mu_k'=\frac{\sum_i\gamma_{ik}x_i}{N_k}.$$

With $r_i=x_i-\mu_k'$ and precision $P=\Sigma_k^{-1}$, the remaining terms are $(N_k\log|P|-\mathrm{tr}(P\sum_i\gamma_{ik}r_ir_i^\top))/2$. Setting the derivative to zero gives $N_k P^{-1}=\sum_i\gamma_{ik}r_ir_i^\top$. Thus

$$\Sigma_k'=\frac{1}{N_k}\sum_i\gamma_{ik}r_ir_i^\top.$$

## Hand calculation from start to convergence

Use **−2, −1, 1, 2**. Start from the inner points −1 and 1, unit variances and equal weights. Use zero regularization here. For the left Gaussian the ratio of right to left density is $\exp(2x)$, so $\gamma_L=1/(1+\exp(2x))$.

| x | Weighted left PDF | Weighted right PDF | Left share | Right share |
|---:|---:|---:|---:|---:|
| −2 | 0.120985 | 0.002216 | 0.982014 | 0.017986 |
| −1 | 0.199471 | 0.026995 | 0.880797 | 0.119203 |
| 1 | 0.026995 | 0.199471 | 0.119203 | 0.880797 |
| 2 | 0.002216 | 0.120985 | 0.017986 | 0.982014 |

Both effective counts are 2, so weights stay at 0.5. The left mean becomes (−2 × 0.982014 − 0.880797 + 0.119203 + 2 × 0.017986) / 2 = −1.344825. Its weighted second moment is (4 × 0.982014 + 0.880797 + 0.119203 + 4 × 0.017986) / 2 = 2.5. Subtracting the squared new mean gives variance 0.691447. Symmetry gives the positive right mean and equal variance.

Repeat with $\gamma_L=1/(1+\exp(2mx/v))$ where m is the positive center and v the shared numerical variance. The initial total log-likelihood is $2\log(0.123201)+2\log(0.226466)$ up to rounding.

| Updates | Left mean | Variance | Total log-likelihood |
|---:|---:|---:|---:|
| 0 | −1.000000 | 1.000000 | −7.158187 |
| 1 | −1.344825 | 0.691447 | −6.461856 |
| 2 | −1.479126 | 0.312186 | −5.724278 |
| 3 | −1.499923 | 0.250230 | −5.675743 |
| 4 | −1.499994 | 0.250019 | −5.675742 |
| 5 | −1.499994 | 0.250018 | −5.675742 |

At update 5 the absolute change in **mean** log-likelihood falls below $10^{-7}$. The hard labels are **0, 0, 1, 1**. The tiny remaining responsibility of the other component explains why the centers differ slightly from ±1.5.

[Open the notebook](dry_run.ipynb)

[Previous lesson](../02_Internal_Working/README.md) · [Module guide](../../README.md) · [Next lesson](../04_From_Scratch/README.md)
