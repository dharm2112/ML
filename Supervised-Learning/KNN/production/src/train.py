"""Tune only on the training partition, then persist the complete pipeline."""
import joblib
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .config import FEATURES, MODEL_PATH, SEED
from .data_loader import load_split, validate_input
from .preprocessing import build_pipeline


def train_model(path=MODEL_PATH):
    X_train, _, y_train, _ = load_split()
    search = GridSearchCV(
        build_pipeline(),
        {"knn__n_neighbors": [3, 5, 9], "knn__weights": ["uniform", "distance"], "knn__p": [1, 2]},
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="f1_macro", n_jobs=1, error_score="raise",
    ).fit(validate_input(X_train), y_train)
    bundle = {"pipeline": search.best_estimator_, "feature_columns": FEATURES,
              "best_params": search.best_params_, "cv_f1_macro": float(search.best_score_),
              "sklearn_version": sklearn.__version__, "seed": SEED}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    print("Best parameters:", bundle["best_params"])
    print("Training CV macro F1:", bundle["cv_f1_macro"])
    return bundle


if __name__ == "__main__":
    train_model()
