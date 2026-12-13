import joblib
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from .config import SEED, MODEL, VERSION, GRID
from .data_loader import load_split, validate
from .preprocessing import build_pipeline
from .utils import logger, save_json


def train_model(path=MODEL):
    X, _, y, _ = load_split()
    columns = list(X.columns)
    X = validate(X, columns)
    cv = StratifiedKFold(4, shuffle=True, random_state=SEED)
    search = GridSearchCV(build_pipeline(), GRID, cv=cv, scoring="roc_auc",
                          n_jobs=1, error_score="raise").fit(X, y)
    # Each calibration fold refits its own imputer, scaler and SVC.
    calibrated = CalibratedClassifierCV(search.best_estimator_, cv=3, method="sigmoid").fit(X, y)
    metadata = dict(version=VERSION, columns=columns, positive_class="malignant",
                    seed=SEED, sklearn=sklearn.__version__, params=search.best_params_,
                    cv_auc=float(search.best_score_), mean=X.mean().to_dict(),
                    std=X.std(ddof=0).to_dict())
    bundle = dict(metadata, model=calibrated)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    save_json(path.with_suffix(".json"), metadata)
    return bundle


if __name__ == "__main__":
    log = logger()
    fitted = train_model()
    log.info("Saved %s with %s", MODEL, fitted["params"])
