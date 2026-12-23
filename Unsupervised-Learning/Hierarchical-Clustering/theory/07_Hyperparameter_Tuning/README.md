# 7 · Hyperparameter Tuning

**Goal** — Tune linkage, metric, count and connectivity.

Run `python sklearn/experiments.py`. The [experiment](../../outputs/experiments.json) builds eight mall trees and evaluates cuts from 2 to 9 groups. Single, complete and average use Euclidean and Manhattan distances. Centroid and Ward use Euclidean only. The SciPy name for Manhattan is cityblock.

The customer service uses Ward for compact standardized groups. Among Ward cuts, five gave silhouette 0.554 and six gave 0.539. The largest silhouette across the wider sweep was 0.577 for five groups under average Manhattan linkage. The scores use different geometries. Inspect stability and the resulting profiles before changing the business rule.

A connectivity graph restricts which observations can link. The Iris example uses 55 nearest neighbors. The same ARI with and without this graph means this particular constraint did not improve that measure. A graph representing adjacent geographic regions could encode a real requirement.

Build a full tree once to inspect multiple cuts. For a single count with connectivity, early stopping can reduce work. Measure peak memory before constructing a dense pair matrix.

## Practice

What would be wrong with ranking a Manhattan and a Euclidean model using only their raw merge heights?

[Module guide](../../README.md) · [Previous lesson](../06_Scikit_Learn/README.md) · [Next lesson](../08_Dendrogram/README.md)
