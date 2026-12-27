# OPTICS interview traps

## 1. Is OPTICS parameter free?

There is no required K, but min_samples determines local support and max_eps limits the neighborhoods. Extraction has its own parameters.

**Follow-up** — Which settings can change without rebuilding the ordering? Try [two fixed cuts](theory/06_Hyperparameter_Tuning/cuts.ipynb).

## 2. Is infinite reachability proof of an outlier?

The first row has no incoming offer. It can still be a core point. In the [worked example](theory/03_Internal_Working/README.md), row 0 starts a group with core distance 3.

**Follow-up** — Separate roots before taking a percentile of finite values.

## 3. Is reachability the distance to the preceding row?

A processed core offers the larger of its core distance and its distance to the candidate. The best offer may come from a much earlier row.

**Follow-up** — Inspect predecessor_ in the [queue exercise](theory/03_Internal_Working/seed_updates.ipynb).

## 4. Do six Xi intervals mean six flat clusters?

Intervals may nest. The [mall experiment](outputs/mall.json) has six intervals and only three flat groups. The endpoints index positions in the order, with both ends included.

**Follow-up** — Use ordering_[43:71] to recover interval [43,70].

## 5. Does a fixed OPTICS cut always match DBSCAN?

An earlier noise row can remain unassigned even when a later core could claim it. In the [comparison](theory/13_Comparison/README.md), radius 0.8 left six noise rows with the cut and five with direct DBSCAN.

**Follow-up** — Neither estimator supplies ordinary prediction on future rows. Check the [batch refit contract](production/README.md).

[50 interview questions](theory/14_Interview_Questions/README.md) · [Module guide](README.md)
