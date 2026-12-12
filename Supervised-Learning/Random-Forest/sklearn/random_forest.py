"""Classification/regression API tour with OOB on complete numeric data."""
import numpy as np
from sklearn.datasets import load_iris, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split


def main():
    X, y = load_iris(return_X_y=True)
    a, b, c, d = train_test_split(X, y, stratify=y, random_state=42)
    classifier = RandomForestClassifier(n_estimators=80, oob_score=True, random_state=42, n_jobs=1).fit(a, c)
    print("Predictions:", classifier.predict(b[:3]), "Probabilities:", classifier.predict_proba(b[:3]))
    print("Test accuracy / OOB accuracy:", classifier.score(b, d), classifier.oob_score_)
    print("Features / trees:", classifier.n_features_in_, classifier.n_estimators)
    print("Importances:", classifier.feature_importances_)
    print("First three tree predictions:", [tree.predict(b[:3]).tolist() for tree in classifier.estimators_[:3]])
    expected = np.mean([tree.predict_proba(b) for tree in classifier.estimators_], axis=0)
    np.testing.assert_allclose(expected, classifier.predict_proba(b))
    X, y = make_regression(n_samples=160, n_features=4, noise=5, random_state=42)
    a, b, c, d = train_test_split(X, y, random_state=42)
    regressor = RandomForestRegressor(n_estimators=80, oob_score=True, random_state=42, n_jobs=1).fit(a, c)
    print("Regression test R2 / OOB R2:", regressor.score(b, d), regressor.oob_score_)
    print("Regression predictions:", regressor.predict(b[:3]))
    median_forest = RandomForestRegressor(n_estimators=30, criterion="absolute_error", random_state=42, n_jobs=1).fit(a, c)
    print("Absolute-error tree criterion, forest mean prediction / test R2:", median_forest.predict(b[:3]), median_forest.score(b, d))


if __name__ == "__main__":
    main()
