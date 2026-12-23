# Hierarchical clustering interview traps

## 1. Does a hierarchy eliminate the need to select K?

It postpones the choice. A full tree contains nested alternatives. A flat partition still needs a count, height or other selection rule.

**Follow-up** — At tied heights some counts have no equivalent horizontal cut. A merge-count cut uses one specific tie order.

## 2. Does a Ward height of 6 add 6 to the squared error?

In the SciPy convention the increase is 6²/2 = 18. See the [derivation](theory/04_Linkage_Methods/README.md).

**Follow-up** — Pair Ward with Euclidean features. Substituting Manhattan distances breaks the sum-of-squares interpretation.

## 3. Are average and centroid linkage interchangeable?

For groups {−2,2} and {0}, the mean cross-distance is 2 while the centroid distance is zero.

**Follow-up** — Centroid linkage can create decreasing merge heights. Use merge order to extract a fixed count when a height cut is ambiguous.

## 4. Do adjacent leaf labels imply the closest observations?

A branch can be rotated without affecting any distance. Read the first shared merge height instead.

**Follow-up** — Cophenetic correlation evaluates the whole tree. Silhouette evaluates a chosen partition.

## 5. Can I call predict on a fitted AgglomerativeClustering model?

It assigns labels to the fitted rows. The [service](production/README.md) adds a nearest-centroid rule for new observations. Four original customers receive different labels under that approximation.

**Follow-up** — A complete refit with new rows can change existing memberships. Test stability and document the version.

[40 questions](theory/15_Interview_Questions/README.md) · [Module guide](README.md)
