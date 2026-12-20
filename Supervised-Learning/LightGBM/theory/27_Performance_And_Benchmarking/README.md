# 27 · Performance And Benchmarking

**Goal** — Benchmark speed and memory honestly.

The benchmark fixes 4,500 training rows, 1,500 test rows, one CPU thread per model, 60 rounds and depth five. It compares LightGBM with two bin counts, XGBoost hist and CatBoost. Record elapsed fit time and average ten warm prediction batches. Tracemalloc covers Python-traced allocations only. Use process and device memory counters for total consumption.

On this run reducing max_bin to 31 lowered fit time from 103 to 70 ms but increased warm batch latency. Repeat in different orders, report median and spread and compare AUC. For GPU tests include transfer and initialization separately. Hardware acceleration may lose on small data.

## Check the calculation

```python
print(round(100*(103-70)/103,1))
```

About 32% shorter in this single fit. No GPU timings were collected.

[Explore the implementation](../../examples/benchmark.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why can equal depth and rounds still produce different work?

[Module guide](../../README.md) · [Previous lesson](../26_Advanced_Concepts/README.md) · [Next lesson](../28_Production_Projects_Interviews/README.md)
