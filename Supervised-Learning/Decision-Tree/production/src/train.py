"""Fit all preprocessing in CV and save pipeline, schema and monitoring baseline."""
import joblib
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .config import MODEL_PATH, SCHEMAS, SEED
from .data_loader import load_dataset
from .monitor import build_reference
from .preprocessing import build_pipeline


def train_model(path=MODEL_PATH):
    X, y = load_dataset("loan", "train")
    schema = SCHEMAS["loan"]
    search = GridSearchCV(build_pipeline(schema), {
        "tree__max_depth": [2, 4, None], "tree__min_samples_leaf": [2, 8],
        "tree__ccp_alpha": [0.0, 0.01],
    }, scoring="f1_macro", cv=StratifiedKFold(4, shuffle=True, random_state=SEED), n_jobs=1, error_score="raise").fit(X, y)
    bundle = {"pipeline": search.best_estimator_, "schema": schema, "classes": search.classes_.tolist(),
              "best_params": search.best_params_, "cv_f1_macro": float(search.best_score_),
              "reference": build_reference(X, schema), "sklearn_version": sklearn.__version__, "seed": SEED}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    print("Best parameters:", bundle["best_params"], "CV macro F1:", bundle["cv_f1_macro"])
    return bundle


if __name__ == "__main__":
    train_model()
