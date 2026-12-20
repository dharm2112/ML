"""Compare seeded searches using training folds only."""
import sys
from pathlib import Path

import lightgbm as lgb
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from churn import DATA, FEATURES, OUT, save


def search():
    x = pd.read_csv(DATA / "churn_train.csv")
    y = x.pop("churned")
    columns = ColumnTransformer([("numbers", "passthrough", FEATURES[:3]),
                                 ("contract", OneHotEncoder(handle_unknown="ignore"), ["contract"])])
    model = Pipeline([("columns", columns), ("tree", lgb.LGBMClassifier(
        random_state=42, verbosity=-1, n_jobs=1, n_estimators=50))])
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    grid = {"tree__num_leaves": [4, 8, 16], "tree__learning_rate": [.03, .08, .15]}
    random = RandomizedSearchCV(model, grid, n_iter=5, scoring="roc_auc", cv=cv,
                                error_score="raise", random_state=42).fit(x, y)

    def objective(trial):
        params = {key: trial.suggest_categorical(key, values) for key, values in grid.items()}
        return cross_val_score(model.set_params(**params), x, y, scoring="roc_auc",
                               cv=cv, error_score="raise").mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(
        seed=42, n_startup_trials=2))
    study.optimize(objective, n_trials=5)
    return dict(random=random.best_params_, random_auc=random.best_score_,
                optuna=study.best_params, optuna_auc=study.best_value)


if __name__ == "__main__":
    save(OUT / "search.json", search())
