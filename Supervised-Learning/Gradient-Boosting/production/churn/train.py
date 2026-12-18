import hashlib
import logging
import joblib
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from .config import DATA, GRID, MODEL, SEED, VERSION
from .data import read
from .pipeline import build
from .metrics import save, report


def train(path=MODEL):
    X, y = read("churn", "train")
    test, truth = read("churn", "test")
    folds = StratifiedKFold(3, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(build(), GRID, n_iter=8, scoring="neg_log_loss",
                                cv=folds, random_state=SEED, error_score="raise").fit(X, y)
    best = search.best_estimator_
    baseline = build().fit(X, y)
    importance = permutation_importance(best, test, truth, scoring="neg_log_loss",
                                        random_state=SEED, n_repeats=5)
    metadata = dict(version=VERSION, sklearn=sklearn.__version__, seed=SEED,
                    sha256=hashlib.sha256((DATA / "churn_train.csv").read_bytes()).hexdigest(),
                    params=search.best_params_, cv_loss=-float(search.best_score_),
                    baseline=report(truth, baseline.predict_proba(test)[:, 1]),
                    tuned=report(truth, best.predict_proba(test)[:, 1]),
                    permutation_loss_increase=dict(zip(X.columns, importance.importances_mean.tolist())),
                    prior=float(y.mean()), missing_rate=float(X.isna().to_numpy().mean()),
                    monthly_share=float((X.contract == "monthly").mean()))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=best, **metadata), path)
    save(path.with_suffix(".json"), metadata)
    logging.info("Trained %s with %s", VERSION, search.best_params_)
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train()
