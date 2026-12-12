"""Version pipeline/schema/data provenance together; reserve the test partition."""
import hashlib
import json
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from .config import MODEL_PATH, MODEL_VERSION, SCHEMA_VERSION, ROOT, SCHEMAS, SEED
from .data_loader import load_dataset
from .monitor import build_reference
from .preprocessing import build_pipeline


def train_model(path=MODEL_PATH):
    X, y = load_dataset()
    schema = SCHEMAS["loan"]
    search = GridSearchCV(build_pipeline(schema), {"forest__max_depth": [4, None],
                         "forest__min_samples_leaf": [2, 6], "forest__max_features": ["sqrt", 1.0]},
                         cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="f1_macro", n_jobs=1, error_score="raise").fit(X, y)
    metadata = {"model_version": MODEL_VERSION, "schema_version": SCHEMA_VERSION, "schema": schema,
                "best_params": search.best_params_, "cv_f1_macro": float(search.best_score_), "seed": SEED,
                "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
                "training_sha256": hashlib.sha256((ROOT / "datasets" / "loan_train.csv").read_bytes()).hexdigest()}
    bundle = dict(metadata, pipeline=search.best_estimator_, reference=build_reference(X, schema),
                  background=X.sample(12, random_state=SEED).reset_index(drop=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Saved", path.name, "CV macro F1:", search.best_score_)
    return bundle


if __name__ == "__main__":
    train_model()
