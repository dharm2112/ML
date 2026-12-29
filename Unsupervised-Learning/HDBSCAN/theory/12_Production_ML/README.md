# 12 Production ML

**Goal** — Train, serve and monitor a frozen pipeline.

## A batch discovery job and a query service

Train on a fixed window of orders. Save the imputer, scaler and density model together. Record the cutoff, [configuration](../../production/config.json), source version, dependency versions and baseline counts. The [service](../../production/api.py) expects the same definitions of recency, frequency and total spend.

[Monitoring simulation](../../outputs/monitor.json) adds 365 days of inactivity to every third customer. Replaying both batches through the frozen model raises rejection from 14.17% to 43.33%. One group receives no assignments. Check date units, missing records and data freshness before attributing this to changed customers.

## Operating checklist

- Compare counts, shares, noise and mean strength over equivalent windows. Set alerts using historical variation and the cost of rejected rows.
- On a sustained shift, refit offline. Compare partitions on common customers and match groups by overlap. Version the label map. Preserve the previous pipeline for rollback.
- Measure wall time and process memory at increasing sample sizes. RSS after minus before misses transient peaks. A dense float64 matrix alone costs 8n² bytes, about 80 GB for 100,000 observations.
- Use neighbor trees when supported. Reduce dimensions and benchmark representative samples. Independently clustering chunks breaks cross-boundary connectivity.

**Exercise.** Follow the [runbook](../../production/README.md). Send a negative order count and verify the service rejects it before inference.

[Previous lesson](../11_Visualization/README.md) · [Module guide](../../README.md) · [Next lesson](../13_Algorithm_Comparison/README.md)
