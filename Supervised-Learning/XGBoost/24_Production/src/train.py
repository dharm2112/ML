from datetime import datetime, timezone
import platform
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from .config import SEED, GRID, DATA, MODELS, VERSION, HOME, CONTRACTS
from .data_loader import read
from .preprocessing import build
from .evaluate import profile, metrics
from .utils import save, event, digest


def train(folder=MODELS, experiments=HOME / "experiments"):
    a, y = read("churn", "train")
    b, truth = read("churn", "test")
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(build(), GRID, n_iter=8, scoring="neg_log_loss",
                                random_state=SEED, cv=cv, error_score="raise").fit(a, y)
    pipeline = search.best_estimator_
    scores = {}
    for name, model in [("one_hot", build(False).fit(a, y)), ("native", build().fit(a, y)),
                        ("tuned", pipeline)]:
        scores[name] = metrics(truth, model.predict_proba(b)[:, 1])
    folder.mkdir(exist_ok=True, parents=True)
    model = pipeline["model"]
    hashes = {}
    for ext in ("json", "ubj"):
        path = folder / ("model." + ext)
        model.save_model(path)
        hashes[path.name] = digest(path)
    meta = dict(version=VERSION, library=xgb.__version__, python=platform.python_version(),
                contracts=CONTRACTS, features=model.get_booster().feature_names,
                dataset=digest(DATA / "churn_train.csv"), files=hashes, seed=SEED,
                params=search.best_params_, cv_loss=-float(search.best_score_),
                reference=profile(a, pipeline.predict_proba(a)[:, 1]), results=scores)
    save(folder / "manifest.json", meta)
    trials = [dict(parameters=p, cv_loss=-float(s)) for p, s in
              zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])]
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    save(experiments / (run + ".json"), dict(run=run, trials=trials, manifest=meta))
    event("train", version=VERSION, run=run, cv_loss=meta["cv_loss"])
    return meta


if __name__ == "__main__":
    meta = train()
    print(meta["params"], {k: v["log_loss"] for k, v in meta["results"].items()})
