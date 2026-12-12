"""Hand-checkable sampling, voting, averaging and correlation calculations."""
import numpy as np


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    sample = rng.integers(0, 5, size=5)
    print("Population indices:", np.arange(5), "Bootstrap:", sample)
    print("OOB:", np.setdiff1d(np.arange(5), np.unique(sample)))
    print("Without replacement:", rng.choice(5, size=5, replace=False))
    print("P(OOB), n=5 / n=1000:", (1 - 1/5)**5, (1 - 1/1000)**1000)
    proba = np.array([[0.51, 0.49], [0.51, 0.49], [0.01, 0.99]])
    hard = np.bincount(proba.argmax(axis=1), minlength=2).argmax()
    print("Hard winner / probability-average winner:", hard, proba.mean(axis=0).argmax())
    predictions = [10, 20, 30]
    print("Regression mean / illustrative weighted mean:", np.mean(predictions), np.average(predictions, weights=[0.2, 0.3, 0.5]))
    print("Variance with sigma²=4, rho=0.2, B=10:", 4 * (0.2 + 0.8 / 10))
    print("P(feature considered) with m=3 of d=9:", 3 / 9)
