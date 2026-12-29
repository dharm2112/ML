import time
import joblib
import psutil
from segments import MODEL, OUT, customers, pipeline, save, summary


def train():
    frame = customers()
    pipe = pipeline()
    process = psutil.Process()
    before = process.memory_info().rss
    start = time.perf_counter()
    pipe.fit(frame)
    elapsed = time.perf_counter() - start
    print("Fit seconds", round(elapsed, 4), "RSS delta bytes", process.memory_info().rss - before)
    model = pipe[-1]
    report = summary(model.labels_)
    report["persistence"] = model.cluster_persistence_.tolist()
    save("baseline.json", report)
    frame.assign(segment=model.labels_, strength=model.probabilities_).to_csv(OUT / "customers.csv")
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL)
    print(report)


if __name__ == "__main__":
    train()
