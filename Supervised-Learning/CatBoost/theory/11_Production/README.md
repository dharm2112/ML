# 11 · Production

**Goal** — Serve and monitor a versioned model.

Follow the [service guide](../../production/README.md). The trainer reserves 75 of 300 training rows for stopping. It refits the selected budget on all 300, writes a native CBM model and metadata, then computes the held-out report. The inference class checks feature names and CatBoost version on load.

One preprocessing function handles training and scoring. Explicit null contracts map to a sentinel. Unknown plan names are rejected at the API boundary to expose schema changes. This is a service policy. CatBoost itself can process previously unseen categories.

The [benchmark](../../outputs/benchmark.json) records median and p95 prediction latency after warm-up, model bytes and process resident memory before loading and after scoring. RSS also includes libraries and allocator state. A difference in RSS is not an exact model size.

Compare missingness and monthly-plan share with training values over useful windows. If the input distribution shifts, verify field units and upstream changes. Track recall, calibration and log loss when outcomes arrive. Keep the previous validated model and its dependencies together for rollback.

## Check the calculation

```python
print(round(20980/1024, 2), 300-75)
```

The saved model was about 20.49 KiB and the pilot used 225 fit rows. Retraining can change file size.

[Explore the implementation](../../production/api.py)

## Practice

What checks should run before replacing the active model and its metadata?

[Module guide](../../README.md) · [Previous lesson](../10_Projects/README.md) · [Next lesson](../12_Interview_Questions/README.md)
