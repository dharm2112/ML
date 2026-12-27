# 12 · Production

**Goal** — Refit bounded batches and monitor stability.

OPTICS has no standard predict method for assigning a new row while keeping an existing ordering fixed. Inserting rows can reduce core distances and change later predecessors, valleys and labels.

The [trainer](../../production/train.py) saves the fitted imputer, scaler, reference matrix and estimator. The [batch service](../../production/predict.py) transforms 1–100 incoming rows using the saved preprocessing, appends them to the 200 reference rows and fits a fresh clone. It returns the labels of incoming rows and diagnostics on the original rows. It never changes the saved reference.

Labels belong to that request. Group 2 in one response might mean something different in the next. For durable segments, align profiles or train and validate a separate assignment rule.

## Monitor changes

- Reference ARI compares original and refitted partitions on the same 200 rows, including noise as one category. It ignores renumbering.
- Noise switch rate measures how often a reference row changes between assigned and unassigned.
- The demo suggests review below ARI 0.8. Calibrate this threshold on representative windows.

Five permutations of the reference rows produced ARIs from 0.681 to 0.940. Replaying the first 100 customers as additional observations gave ARI 0.529 and a noise-switch rate of 0.225. Duplication changes density. The [profile](../../outputs/profile.json) records warm execution time and resident memory for each batch size. For large workloads prefer scheduled refits and resource limits.

## Practice

Why does submitting two batches separately give a different problem from submitting their union?

[Module guide](../../README.md) · [Previous lesson](../11_Projects/README.md) · [Next lesson](../13_Comparison/README.md)
