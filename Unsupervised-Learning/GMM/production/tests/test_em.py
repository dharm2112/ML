import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm
from sklearn.mixture import GaussianMixture
from em import Mixture, LINE, START, clouds, expectation, maximize, gaussian, log_pdf


def test_densities():
    np.testing.assert_allclose(gaussian(LINE, 2, 4), norm.pdf(LINE, 2, 2))
    x, _ = clouds()
    cov = np.array([[2, .4], [.4, 1]])
    np.testing.assert_allclose(log_pdf(x, [1, 2], cov),
                               multivariate_normal.logpdf(x, [1, 2], cov))


def test_hand_calculation():
    r, scores = expectation(LINE, *START)
    np.testing.assert_allclose(r[:, 0], [.982014, .880797, .119203, .017986], atol=1e-6)
    assert scores.sum() == pytest.approx(-7.158187)
    w, m, c = maximize(LINE, r, 0)
    np.testing.assert_allclose(w, [.5, .5])
    np.testing.assert_allclose(m[:, 0], [-1.344825, 1.344825], atol=1e-6)
    np.testing.assert_allclose(c, .691447, atol=1e-6)


def test_against_library():
    w, means, cov = START
    m = Mixture(2, reg=0, tol=1e-10).fit(LINE, means, cov)
    ref = GaussianMixture(2, weights_init=w, means_init=means, precisions_init=cov,
                          reg_covar=0, random_state=42, tol=1e-10).fit(LINE)
    assert m.converged
    np.testing.assert_allclose(m.score_samples(LINE), ref.score_samples(LINE), atol=1e-7)
    np.testing.assert_allclose(m.predict_proba(LINE), ref.predict_proba(LINE), atol=1e-7)
    np.testing.assert_array_equal(m.predict(LINE), [0, 0, 1, 1])


def test_full_fit():
    x, _ = clouds()
    m = Mixture(3).fit(x)
    assert m.converged and min(np.diff(m.history)) >= -1e-8
    np.testing.assert_allclose(m.predict_proba(x).sum(axis=1), 1)
    assert np.linalg.eigvalsh(m.covariances).min() > 0
    assert np.isfinite(m.score_samples([[1000, -1000]])).all()


def test_singular_and_invalid():
    m = Mixture(1).fit(np.ones((4, 2)))
    assert np.linalg.eigvalsh(m.covariances).min() > 0
    with pytest.raises(ValueError):
        Mixture(5).fit(LINE)
    with pytest.raises(ValueError):
        maximize(LINE, np.zeros((4, 2)))
