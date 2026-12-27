"""Warm local refit latency, reference stability and resident memory."""
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"production"))
from segments import MODEL, mall, save
from predict import Service


def measure():
    proc = psutil.Process()
    rows = mall().to_dict("records")
    results = dict(model_bytes=MODEL.stat().st_size, rss_before=proc.memory_info().rss)
    service = Service()
    for count in [1,50,100]:
        batch = rows[:count]
        result = service.score(batch)
        times = []
        for _ in range(10):
            start = perf_counter()
            service.score(batch)
            times.append(1000*(perf_counter()-start))
        results[str(count)] = dict(median_ms=float(np.median(times)),
                                   p95_ms=float(np.percentile(times,95)),
                                   reference_ari=result["reference_ari"],
                                   noise_switch=result["reference_noise_switch_rate"])
    results["rss_after"] = proc.memory_info().rss
    return results


if __name__ == "__main__":
    save("profile.json",measure())
