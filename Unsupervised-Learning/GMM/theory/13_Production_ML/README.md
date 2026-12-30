# 13 Production ML

**Goal** — Train, serve and monitor a saved pipeline.

## Train and preserve the whole pipeline

The [training job](../../production/train.py) reserves 48 of 240 customers. The training pipeline estimates medians and standardization on 192 rows, then fits three full Gaussians. It checks convergence and verifies probabilities after a joblib round trip. The [baseline](../../outputs/baseline.json) records holdout log density and component usage. This random split measures interpolation across customers. For a future campaign also validate on a later window.

## Separate fitted parameters from live traffic

| Signal | Interpretation |
|---|---|
| weights_ | Fixed prior shares of a deployed version. Compare across aligned refits. |
| Mean posterior by component | Estimated component shares in the current batch. |
| Mean log density | Unusual batches can depress this even when shares barely change. |
| Minimum eigenvalue and condition number | Near-zero axes or extreme ratios can signal unstable covariance estimates. |
| Latency percentiles | Run repeated warmed predictions at representative batch sizes. |

[Simulated drift](../../outputs/drift.json) adds 180 days of inactivity to every third customer. Mean log density drops by about 3.52 while the largest absolute membership-share change stays below 0.00003. Watching shares alone would miss the shift.

Check feature units and data freshness first. Review persistent drift against historical variation. Retrain offline, compare held-out performance, match components by shared customers and version the mapping before rollout. The demo uses example covariance warning thresholds. Adapt them to feature scales and error costs.

**Exercise.** Follow the [runbook](../../production/README.md), send an outlying profile and inspect both confidence and log density.

[Previous lesson](../12_Visualization/README.md) · [Module guide](../../README.md) · [Next lesson](../14_Algorithm_Comparison/README.md)
