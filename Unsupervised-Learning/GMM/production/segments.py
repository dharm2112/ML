from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
OUT = ROOT / "outputs"
FIG = OUT / "visualizations"
MODEL = ROOT / "production/models/gmm-v1.joblib"
FIELDS = ["days_since", "orders", "total"]


def customers():
    df = pd.read_csv(DATA / "transactions.csv", parse_dates=["date"])
    frame = df.groupby("customer").agg(last_date=("date", "max"), orders=("amount", "size"),
                                       total=("amount", "sum"))
    frame["days_since"] = (pd.Timestamp("2025-01-01") - frame.last_date).dt.days
    return frame[FIELDS]


def pipeline():
    params = json.loads((ROOT / "production/config.json").read_text())
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), GaussianMixture(**params))


def save(name, report):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


def inspect_batch(pipe, frame):
    x = pipe[:-1].transform(frame[FIELDS])
    model = pipe[-1]
    report = dict(rows=len(x), mean_log_density=model.score(x),
                  weights=model.weights_.tolist(),
                  mean_memberships=model.predict_proba(x).mean(axis=0).tolist(),
                  hard_counts=np.bincount(model.predict(x), minlength=model.n_components).tolist(),
                  converged=bool(model.converged_), iterations=int(model.n_iter_))
    # Expand compact storage so the same diagnostics work for all four types.
    cov = model.covariances_
    if model.covariance_type == "spherical":
        cov = cov[:, None, None] * np.eye(x.shape[1])
    elif model.covariance_type == "diag":
        cov = np.array([np.diag(v) for v in cov])
    elif model.covariance_type == "tied":
        cov = cov[None]
    report["min_eigenvalue"] = float(np.linalg.eigvalsh(cov).min())
    report["max_condition_number"] = float(np.linalg.cond(cov).max())
    report["covariance_warning"] = bool(report["min_eigenvalue"] <= 1.01*model.reg_covar
                                        or report["max_condition_number"] > 1e6)
    return report


def infer(pipe, frame):
    x = pipe[:-1].transform(frame[FIELDS])
    p = pipe[-1].predict_proba(x)
    return p, pipe[-1].score_samples(x)
