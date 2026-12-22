# 13 · Production

**Goal** — Train, serve and monitor a versioned pipeline.

Follow the [service guide](../../production/README.md). A ColumnTransformer selects fields, imputes and standardizes. The fitted Pipeline includes K-Means. A joblib bundle stores the pipeline, library version, segment proportions and training distance percentile. Scoring uses transform so each row returns both nearest ID and distance.

## Two drift checks

For reference proportions p and current proportions q, total variation is half the sum of absolute differences. It ranges from zero to one. Separately compute the share of incoming distances above the training 95th percentile. The first detects group-mix changes. The second detects customers moving far from centers even if proportions remain stable.

The [replay experiment](../../outputs/profile.json) gave variation zero and far fraction 0.05 on training rows. A deliberately shifted batch reached 0.805 and 1.0 respectively. The example flags at least 50 rows with either score above 0.2. These are illustrative settings. Calibrate over representative time windows and investigate upstream changes.

Measure median and p95 latency and process resident memory. The script includes validation and preprocessing but excludes HTTP transport. Before releasing new centers, align or rename groups based on their original-unit profiles. Keep the prior artifact for rollback.

## Practice

How could segment IDs swap even when customer behavior has barely changed?

[Module guide](../../README.md) · [Previous lesson](../12_Projects/README.md) · [Next lesson](../14_Comparisons/README.md)
