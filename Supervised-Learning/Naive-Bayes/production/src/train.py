import hashlib
import joblib
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from .config import MODEL, SEED, VERSION, GRID, ROOT
from .data_loader import split
from .preprocessing import pipeline
from .utils import save_json, logger


def train(path=MODEL):
    X, _, y, _ = split()
    search = GridSearchCV(pipeline(), GRID, scoring="f1_macro", error_score="raise",
                          cv=StratifiedKFold(3, shuffle=True, random_state=SEED)).fit(X, y)
    model = search.best_estimator_
    metadata = dict(version=VERSION, seed=SEED, sklearn=sklearn.__version__,
                    corpus_sha256=hashlib.sha256((ROOT / "datasets/spam.csv").read_bytes()).hexdigest(),
                    best_params=search.best_params_, cv_macro_f1=float(search.best_score_),
                    training_spam_rate=y.count("spam") / len(y), classes=model.classes_.tolist())
    bundle = dict(metadata, pipeline=model)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    save_json(path.with_suffix(".json"), metadata)
    return bundle


if __name__ == "__main__":
    logger().info("Selected %s", train()["best_params"])
