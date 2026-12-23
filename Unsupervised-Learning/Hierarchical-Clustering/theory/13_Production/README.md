# 13 · Production

**Goal** — Separate historical labels from new-row assignment.

Follow the [FastAPI guide](../../production/README.md). The [trainer](../../production/train.py) saves the imputer, scaler, fitted Ward tree, group means and monitoring baseline together. A fixed seed controls the ten 80% subsamples used for stability checks. Mean adjusted Rand agreement with the original partition on shared rows was 0.978. These checks hold the chosen count fixed.

The [service](../../production/predict.py) transforms incoming rows with the saved pipeline and finds their nearest standardized Ward centroid. This is a practical approximation for low-latency requests. A complete refit could move existing records. On the reference customers this rule agreed on 196 of 200 rows. Zero-based rows 45, 124, 146 and 160 differed. The [circled examples](../../outputs/visualizations/mall.png) show where.

## Monitor a frozen model

Track half the sum of absolute differences between baseline and batch cluster proportions. Also track the fraction beyond the reference 95th percentile of nearest-center distance. The alert requires 50 or more rows and either measure above 0.2. The [profile](../../outputs/profile.json) replays original rows and an intentionally shifted batch. These thresholds need calibration for real use.

Compare IDs only within a version. After refitting, align profiles and measure ARI on common observations. Preserve the prior artifact for rollback.

## Practice

Could the proportions stay constant while every point moves farther from its assigned centroid?

[Module guide](../../README.md) · [Previous lesson](../12_Projects/README.md) · [Next lesson](../14_Comparison/README.md)
