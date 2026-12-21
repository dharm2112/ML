"""Compare three searches on the same folds, without opening the test set."""
import sys
from pathlib import Path

import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from churn import BASE, DATA, OUT, features, save


def run():
    frame = pd.read_csv(DATA / "churn_train.csv")
    x, y = features(frame), frame.churned
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    space = {"depth": [3, 5], "learning_rate": [.04, .1], "l2_leaf_reg": [1, 5]}
    # Keep mutable feature lists out of sklearn's estimator cloning step.
    model = CatBoostClassifier(**BASE, iterations=60)
    fit_options = {"cat_features": ["contract"]}
    options = dict(cv=cv, scoring="roc_auc", refit=False, error_score="raise")
    results = {}
    for search in [GridSearchCV(model, space, **options),
                   RandomizedSearchCV(model, space, n_iter=5, random_state=42, **options)]:
        search.fit(x, y, **fit_options)
        results[type(search).__name__] = dict(auc=search.best_score_, params=search.best_params_)

    def objective(trial):
        params = {k: trial.suggest_categorical(k, choices) for k, choices in space.items()}
        return cross_val_score(model.set_params(**params), x, y, cv=cv,
                               params=fit_options, scoring="roc_auc", error_score="raise").mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=2))
    study.optimize(objective, n_trials=5)
    results["Optuna"] = dict(auc=study.best_value, params=study.best_params)
    return results


if __name__ == "__main__":
    save(OUT / "search.json", run())
