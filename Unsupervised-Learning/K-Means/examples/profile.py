"""Measure local inference including validation, excluding network time."""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from predict import Service
from segments import MODEL, mall, save


def measure():
    process = psutil.Process()
    rows = mall().to_dict("records")
    results = {"model_bytes": MODEL.stat().st_size, "rss_before": process.memory_info().rss}
    service = Service()
    for n in [1, 200]:
        batch = rows[:n]
        service.score(batch)
        times = []
        for _ in range(30):
            start = perf_counter()
            service.score(batch)
            times.append(1000*(perf_counter()-start))
        results[str(n)] = dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times,95)))
    results["rss_after"] = process.memory_info().rss
    results["baseline"] = service.score(rows)["monitoring"]
    results["shifted"] = service.score([dict(income_k=200, spending_score=98)]*100)["monitoring"]
    return results


if __name__ == "__main__":
    save("profile.json", measure())
