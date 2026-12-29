"""Exercise a frozen model with a simulated increase in inactivity."""
import joblib
from segments import MODEL, customers, predict, save, summary


def monitor(pipe, frame):
    labels, strengths = predict(pipe, frame)
    report = summary(labels)
    report["mean_strength"] = float(strengths.mean())
    return report


if __name__ == "__main__":
    pipe = joblib.load(MODEL)
    x = customers()
    shifted = x.copy()
    shifted.iloc[::3, 0] += 365
    before, after = monitor(pipe, x), monitor(pipe, shifted)
    save("monitor.json", dict(reference=before, simulated=after,
                              noise_change_pp=round(after["noise_percent"] - before["noise_percent"], 2)))
