"""Multiclass SAMME and AdaBoost.R2 on offline data."""
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from loan import ROOT, classifier, report


def digits():
    x, y = load_digits(return_X_y=True)
    train, test, labels, actual = train_test_split(x, y, stratify=y, random_state=42)
    model = classifier(depth=4, rounds=80).fit(train, labels)
    pred = model.predict(test)
    return dict(accuracy=accuracy_score(actual, pred),
                confusion=confusion_matrix(actual, pred).tolist(),
                first_errors=model.estimator_errors_[:5].tolist(),
                first_votes=model.estimator_weights_[:5].tolist(),
                pixel_importance=model.feature_importances_.reshape(8, 8).tolist())


def housing():
    train, test = [np.loadtxt(ROOT / f"datasets/housing_{part}.csv",
                             delimiter=",", skiprows=1) for part in ("train", "test")]
    results = {}
    for model in (AdaBoostRegressor(random_state=42), RandomForestRegressor(random_state=42)):
        model.fit(train[:, :-1], train[:, -1])
        actual, pred = test[:, -1], model.predict(test[:, :-1])
        results[type(model).__name__] = dict(mae=mean_absolute_error(actual, pred),
                                             rmse=np.sqrt(mean_squared_error(actual, pred)),
                                             r2=r2_score(actual, pred))
    return results


if __name__ == "__main__":
    scores = dict(digits=digits(), housing=housing())
    print(scores["digits"]["accuracy"], scores["housing"])
    report("projects.json", scores)
