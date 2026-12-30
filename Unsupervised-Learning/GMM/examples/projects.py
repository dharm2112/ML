from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "production"), str(ROOT / "from-scratch")])
from segments import OUT, FIG, save
from segments import DATA, customers, pipeline, infer
from sklearn.datasets import load_digits
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import train_test_split


def shopping(ax):
    frame = customers()
    pipe = pipeline().fit(frame)
    p, density = infer(pipe, frame)
    hard = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(pipe[:-1].transform(frame))
    frame.assign(kmeans=hard, component=p.argmax(1), confidence=p.max(1), log_density=density,
                 p0=p[:, 0], p1=p[:, 1], p2=p[:, 2]).to_csv(OUT / "customers.csv")
    dots = ax.scatter(frame.orders, frame.total, c=p.max(1), cmap="viridis", s=15)
    ax.figure.colorbar(dots, ax=ax, label="Largest posterior")
    ax.set(title="Customer profiles", xlabel="Orders", ylabel="Total spend")
    reports = {}
    for scaler in (StandardScaler(), MinMaxScaler(), RobustScaler()):
        x = scaler.fit_transform(frame)
        labels = GaussianMixture(3, random_state=42, n_init=5, reg_covar=1e-4).fit_predict(x)
        reports[type(scaler).__name__] = adjusted_rand_score(p.argmax(1), labels)
    return dict(ari_kmeans=adjusted_rand_score(hard, p.argmax(1)),
                below_90_percent=int((p.max(1) < .9).sum()), ari_vs_standard=reports)


def anomalies(ax):
    df = pd.read_csv(DATA / "fraud_train.csv")
    fit, remaining = train_test_split(df, test_size=.4, random_state=42)
    calibration, test = train_test_split(remaining, test_size=.5, random_state=42)
    features = ["amount", "transactions_day", "distance_km"]
    scaler = make_pipeline(SimpleImputer(strategy="median"), RobustScaler()).fit(fit[features])
    m = GaussianMixture(3, covariance_type="diag", n_init=5, random_state=42)
    m.fit(scaler.transform(fit[features]))
    cutoff = np.quantile(m.score_samples(scaler.transform(calibration[features])), .05)
    scores = m.score_samples(scaler.transform(test[features]))
    alerts = scores < cutoff
    test.assign(log_density=scores, alert=alerts).sort_values("log_density").to_csv(
        OUT / "alerts.csv", index_label="row")
    ax.scatter(scaler[0].transform(test[features])[:, 0], scores,
               c=np.where(alerts, "tomato", "steelblue"))
    ax.axhline(cutoff, ls="--", color="black")
    ax.set(title="Unseen transactions", xlabel="Amount", ylabel="Log density")
    return dict(cutoff=cutoff, alerts=int(alerts.sum()), positives=int(test.fraudulent.sum()),
                hits=int(test.fraudulent[alerts].sum()), auc=roc_auc_score(test.fraudulent, -scores)
                if test.fraudulent.nunique() == 2 else None)


def images(ax):
    digits = load_digits()
    x = PCA(20, random_state=42).fit_transform(digits.data)
    m = GaussianMixture(10, covariance_type="diag", random_state=42, n_init=3).fit(x)
    p = m.predict_proba(x)
    labels = p.argmax(1)
    pd.DataFrame(p, columns=[f"p{i}" for i in range(10)]).assign(
        component=labels, digit=digits.target).to_csv(OUT / "digits.csv", index=False)
    ax.scatter(*x[:, :2].T, c=labels, cmap="tab10", s=5)
    ax.set(title="Handwritten digits", xlabel="PC 1", ylabel="PC 2")
    fig, axes = plt.subplots(3, 10, figsize=(11, 4), layout="constrained")
    for k in range(10):
        ids = np.argsort(p[:, k])[-3:][::-1]
        for row, idx in enumerate(ids):
            axes[row, k].imshow(digits.images[idx], cmap="gray")
            axes[row, k].axis("off")
        axes[0, k].set_title(f"C{k}")
    fig.suptitle("Three high-membership images per component")
    fig.savefig(FIG / "digits.png", dpi=130)
    return dict(rows=len(x), ari=adjusted_rand_score(digits.target, labels))


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    save("projects.json", dict(customers=shopping(axes[0]), transactions=anomalies(axes[1]),
                               digits=images(axes[2])))
    fig.savefig(FIG / "projects.png", dpi=130)
