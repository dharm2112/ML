import sys
from pathlib import Path

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from segments import FIG, DATA, save, summary
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

if __name__ == "__main__":
    df = pd.read_csv(DATA / "fraud_train.csv")
    df.loc[::10, "amount"] = np.nan
    reports = {}
    for scaler in (StandardScaler(), MinMaxScaler(), RobustScaler()):
        transform = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), scaler),
             ["amount", "transactions_day", "distance_km"]),
            ("channel", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["channel"])])
        x = transform.fit_transform(df)
        reports[type(scaler).__name__] = summary(hdbscan.HDBSCAN(min_cluster_size=15).fit_predict(x))
    digits = load_digits().data
    reduced = PCA(20, random_state=42).fit_transform(digits)
    labels = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5).fit_predict(reduced)
    reports["digits"] = summary(labels)
    save("preprocessing.json", reports)
    FIG.mkdir(parents=True, exist_ok=True)
    for label in np.unique(labels):
        style = dict(color="gray", marker="x", alpha=.25) if label == -1 else {}
        plt.scatter(*reduced[labels == label, :2].T, s=8, **style)
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title("Digits clustered in 20 dimensions, viewed in two")
    plt.savefig(FIG / "digits.png", dpi=130)
