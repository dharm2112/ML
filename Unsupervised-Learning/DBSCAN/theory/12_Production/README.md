# 12 · Production

**Goal** — Serve new rows without pretending to refit.

Standard DBSCAN assigns rows in the fitted sample. Adding observations can create cores or join old groups. There is no general predict method preserving both the original partition and the exact result of refitting.

| Strategy | What it answers |
|---|---|
| Refit on old and new rows | What is the density structure of the combined dataset? |
| Cluster a new batch independently | What groups exist in this window? Align IDs before comparing windows |
| Keep the training cores fixed | Which existing core group is the nearest within ε? |
| Train a separate classifier | Can a supervised approximation reproduce the historical assignments? Validate rejection behavior separately |

The [API](../../production/README.md) uses the third rule. The scaler, ε, core rows, labels and reference shares are saved together. A missing match yields −1. If several groups match, return the nearest and set ambiguous=true. Exact ties use the first stored core. The rule matched all 200 historical mall labels in this run. It can differ on shared borders.

The [profile](../../outputs/profile.json) compares cluster and noise proportions using total variation, half the sum of absolute share differences. The reference noise fraction was 0.115. A shifted batch of 100 identical distant points produced only −1 and variation 0.885. Refitting that batch would create a dense group. Treat this discrepancy as a reason to review the reference model.

The demonstration alerts on at least 50 rows and variation above 0.2. Calibrate thresholds for real time windows. Monitor latency, memory and ambiguous matches too.

## Practice

Why does processing 100 identical distant requests together leave them all unmatched under the frozen rule?

[Module guide](../../README.md) · [Previous lesson](../11_Projects/README.md) · [Next lesson](../13_Comparison/README.md)
