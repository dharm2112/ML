"""Generate a reproducible transaction log and quantize a bundled photograph."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.datasets import load_sample_image
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from segments import FIG, ROOT, save


def transactions():
    rng = np.random.default_rng(42)
    rows = []
    for customer in range(240):
        # Each archetype has a different purchase rate, inactivity and typical basket.
        rate, idle, basket = [(2, 100, 30), (6, 25, 55), (16, 2, 100)][customer % 3]
        for _ in range(1+rng.poisson(rate)):
            days = idle + int(rng.integers(0, 180))
            date = datetime(2025, 1, 1) - timedelta(days=days)
            rows.append((customer, date, round(rng.lognormal(np.log(basket), .4), 2)))
    return pd.DataFrame(rows, columns=["customer", "date", "amount"])


def rfm(df):
    grouped = df.groupby("customer")
    return pd.DataFrame({"recency": (pd.Timestamp("2025-01-01")-grouped.date.max()).dt.days,
                         "frequency": grouped.size(), "monetary": grouped.amount.sum()})


def customers():
    path = ROOT / "datasets/transactions.csv"
    transactions().to_csv(path, index=False)
    data = rfm(pd.read_csv(path, parse_dates=["date"]))
    x = StandardScaler().fit_transform(np.log1p(data))
    labels = KMeans(3, n_init=20, random_state=42).fit_predict(x)
    means = data.assign(segment=labels).groupby("segment").mean().round(2)
    means["count"] = np.bincount(labels)
    fig = plt.figure(figsize=(8, 6), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*data.values.T, c=labels, cmap="viridis", alpha=.75)
    ax.set(xlabel="Days since purchase", ylabel="Orders", zlabel="Total spend",
           title="Simulated shoppers in original RFM units")
    fig.savefig(FIG / "rfm.png", dpi=140)
    plt.close(fig)
    return means.reset_index().to_dict("records")


def colors():
    rgb = load_sample_image("china.jpg")[::2, ::2]
    pixels = rgb.reshape(-1, 3).astype(float)
    sample = np.random.default_rng(42).choice(len(pixels), 5000, replace=False)
    model = KMeans(16, n_init=5, random_state=42).fit(pixels[sample])
    codes = model.predict(pixels).astype(np.uint8).reshape(rgb.shape[:2])
    palette = model.cluster_centers_.round().astype(np.uint8)
    reduced = palette[codes]
    indexed = Image.fromarray(codes)
    indexed.putpalette(palette.ravel().tolist())
    indexed.save(FIG / "palette.png", bits=4)
    with Image.open(FIG / "palette.png") as saved:
        np.testing.assert_array_equal(np.asarray(saved.convert("RGB")), reduced)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, data, title in zip(axes, [rgb, reduced], ["Input RGB", "16 colors"]):
        ax.imshow(data)
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(FIG / "compression.png", dpi=140)
    plt.close(fig)
    return dict(pixels=len(pixels), raw_rgb_bytes=rgb.nbytes,
                indexed_png_bytes=(FIG/"palette.png").stat().st_size,
                mse=float(((rgb.astype(float)-reduced)**2).mean()))


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        save("projects.json", dict(rfm=customers(), image=colors()))
