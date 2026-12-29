"""Compare income and spending profiles on the repository mall sample."""
import sys
from pathlib import Path

import pandas as pd
import hdbscan
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from segments import ROOT, OUT, summary

if __name__ == "__main__":
    data = pd.read_csv(ROOT.parent / "K-Means/datasets/Mall_Customers.csv")
    x = data[["Annual Income (k$)", "Spending Score (1-100)"]]
    labels = hdbscan.HDBSCAN(min_cluster_size=12, min_samples=5).fit_predict(
        StandardScaler().fit_transform(x))
    profiles = x.groupby(labels).median()
    profiles["count"] = x.groupby(labels).size()
    OUT.mkdir(exist_ok=True)
    profiles.to_csv(OUT / "mall_profiles.csv", index_label="segment")
    print(summary(labels))
