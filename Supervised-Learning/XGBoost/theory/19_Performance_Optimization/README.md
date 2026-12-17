# 19 · Performance and deployment costs

Run [benchmark.py](../../examples/benchmark.py) with `--cuda` where available. The benchmark checks the device reported by the trained booster and marks a CPU fallback as skipped. It uses 16,000 training rows, 4,000 prediction rows, 12 columns, 40 rounds, depth four and two CPU threads.

| Method | Observed fit seconds | RMSE |
|---|---:|---:|
| CPU exact | 4.94 | 1.561 |
| CPU approx | 1.37 | 1.583 |
| CPU hist | 0.57 | 1.583 |
| CUDA hist on RTX 3050 laptop | 1.17 | 1.583 |

These are single-run observations from [the saved report](../../outputs/benchmark.json). Fit includes input conversion and startup. Prediction uses a prepared DMatrix. Tracemalloc sees traced Python allocations, excluding much native RAM and device memory. Model bytes measure serialized size. Repeat warm and cold runs on an otherwise idle system and measure process RSS and GPU memory separately for capacity planning.

## Where the work goes

A rough dense histogram scan across M rounds, n rows, p features and d levels takes O(Mnpd) accumulation work plus bin scans. Here 40 × 16000 × 12 × 4 ≈ 31 million row-feature visits. A single result needs at most 40 × 4 = 160 branch decisions for these trees. With 256 bins, two 8-byte statistics and 12 features, a simple histogram needs about 49,152 bytes per active node before overhead.

Compact bin indices and cache-local blocks reduce memory traffic. CSR saves space when most entries are absent. Threaded split search can parallelize independent feature statistics within a round. Keep CPU worker count times threads per worker within your budget. CUDA can benefit larger batches, but data movement and startup can dominate small jobs.

Use [external memory](https://xgboost.readthedocs.io/en/stable/tutorials/external_memory.html) with batched iterators and fast local cache when data exceed RAM. Distributed Dask or Spark training shards rows and combines split statistics. Keep ranking groups intact and benchmark communication. For serving, load once, reuse the booster, batch work and measure p50/p95 with preprocessing included.

## Practice

Increase row count tenfold if memory permits. Alternate CPU and GPU order and report the median of five runs. Separate conversion time from prediction time.

[Course guide](../../README.md) · [Next lesson](../20_From_Scratch/README.md)
