# 19 · Diagnose training and inference

First reproduce the issue with a fixed split and seed. Log the package versions, input schema, loss units, class order and actual number of stages. Compare against a constant predictor before increasing capacity.

| Observation | Check | Next experiment |
|---|---|---|
| Both curves plateau early at high loss | Learning rate, missing signal, labels | Increase rounds, then try one more level |
| Fit improves while validation deteriorates | Noisy labels, deep leaves, leakage | Stop earlier, raise minimum support or shrink the rate |
| A few enormous residuals dominate | Units, bad labels, heavy tails | Compare MAE and Huber against squared loss |
| Accuracy looks high but positives disappear | Prevalence, label mapping, threshold | Stratify, inspect precision–recall, try weights |
| Scores diverge or probabilities saturate | Gradient sign, link, Hessian denominator | Check one hand calculation and reduce the step |
| Missing values break prediction | Training and serving transformations | Reload the same fitted pipeline |
| Training stalls | Weak gains, coarse bins, aggressive tolerance | Inspect staged loss before adjusting patience |

## Cost model

For M rounds, K trees per round, d levels, n rows and p candidate features, a simplified balanced split scan costs O(MKdpn), plus any sorting or binning work. Histogram methods aggregate rows and scan bin totals. Single-row tree traversal takes O(MKd) comparisons plus preprocessing. Storage grows with total node count. A 100-stage, three-class, depth-four ensemble can require 1,200 comparisons per row.

Profile fit and serving separately. Narrow search ranges, reduce feature width, batch predictions and limit simultaneous folds when RAM is scarce. Rounds depend on previous predictions. Parallelize independent folds or feature scans while avoiding nested CPU oversubscription. Record seeds and use repeated measurements before attributing a speed difference to a model.

## Practice

Use [the benchmark](../../outputs/benchmark.json) to compare measured speed and score. Then time single-row and 100-row calls through the same loaded churn bundle. Report per-row latency and throughput.

[Module guide](../../README.md) · [Next lesson](../20_Projects/README.md)
