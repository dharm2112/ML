"""Compare fixed baselines on shared splits and inspect held-out errors."""
from pathlib import Path
import sys

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, log_loss, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import (BernoulliNB, CategoricalNB, ComplementNB,
                                 GaussianNB, MultinomialNB)
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from src.config import OUTPUT, SEED
from src.data_loader import split
from src.utils import save_json

CV = StratifiedKFold(3, shuffle=True, random_state=SEED)


def evaluate(model, data):
    train, test, labels, truth = data
    cv = cross_val_score(model, train, labels, cv=CV, scoring="f1_macro", error_score="raise")
    model.fit(train, labels)
    pred = model.predict(test)
    positive = model.classes_[1]
    scores = model.predict_proba(test)[:, 1]
    actual = np.asarray(truth) == positive
    errors = [dict(row=int(i), actual=str(truth[i]), predicted=str(pred[i]),
                   positive_probability=float(scores[i]))
              for i in np.flatnonzero(pred != truth)]
    return dict(classes=model.classes_.tolist(), cv_macro_f1=cv.tolist(),
                report=classification_report(truth, pred, output_dict=True, zero_division=0),
                matrix=confusion_matrix(truth, pred, labels=model.classes_).tolist(),
                auc=float(roc_auc_score(actual, scores)),
                average_precision=float(average_precision_score(actual, scores)),
                log_loss=float(log_loss(actual, scores)), errors=errors)


def medical_data():
    X, y = load_breast_cancer(return_X_y=True)
    labels = np.where(y == 0, "malignant", "benign")
    return train_test_split(X, labels, stratify=labels, random_state=SEED, test_size=.25)


def run():
    results = {}
    # Every pixel is an integer from 0 to 16. Reserve every possible level.
    X, y = load_digits(return_X_y=True)
    keep = np.isin(y, [3, 8])
    digits = train_test_split(X[keep], y[keep], stratify=y[keep], random_state=SEED)
    for model in (GaussianNB(), MultinomialNB(), BernoulliNB(binarize=7.5),
                  CategoricalNB(min_categories=17), ComplementNB()):
        results["digits_" + type(model).__name__] = evaluate(model, digits)
    for corpus in ("spam", "sentiment"):
        data = split(corpus)
        models = {
            "counts": make_pipeline(CountVectorizer(), MultinomialNB()),
            "binary": make_pipeline(CountVectorizer(binary=True), BernoulliNB(binarize=None)),
            "tfidf": make_pipeline(TfidfVectorizer(), MultinomialNB()),
        }
        if corpus == "spam":
            models["complement"] = make_pipeline(CountVectorizer(), ComplementNB(norm=True))
        else:
            # Inner search runs within each outer CV training fold.
            models["tuned"] = RandomizedSearchCV(
                make_pipeline(TfidfVectorizer(), SelectPercentile(chi2), MultinomialNB()),
                {"selectpercentile__percentile": [70, 100],
                 "multinomialnb__alpha": [.1, .5, 1., 2.],
                 "multinomialnb__fit_prior": [True, False]},
                n_iter=6, scoring="f1_macro", cv=CV, random_state=SEED, error_score="raise")
        for name, model in models.items():
            result = evaluate(model, data)
            if name == "tuned":
                result["params"] = model.best_params_
            results[corpus + "_" + name] = result

    data = medical_data()
    base = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
    results["wisconsin"] = evaluate(base, data)
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=CV)
    results["wisconsin_calibrated"] = evaluate(calibrated, data)
    save_json(OUTPUT / "projects.json", results)
    for name, row in results.items():
        print(name, row["matrix"], "log loss", round(row["log_loss"], 4))


if __name__ == "__main__":
    run()
