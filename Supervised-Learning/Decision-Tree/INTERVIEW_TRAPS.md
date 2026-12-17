# Decision trees · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](examples/manual_calculations.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Can every possible first split have zero gain even though a perfect tree exists?

With equally frequent binary pairs 00, 01, 10 and 11 and XOR labels 0, 1, 1 and 0, each individual feature leaves two balanced children. A second split on the other feature makes all leaves pure.

**Follow-up** What stops the tree from discovering this? A strictly positive minimum impurity decrease blocks the first split. Some implementations allow zero-gain splits.

## 2. Can a monotonic transformation change predictions while preserving all training partitions?

Yes. With training values 1 and 9 the midpoint is 5. After squaring the positive inputs, the midpoint becomes 41, equivalent to about 6.40 in original units. A new value of 6 changes sides even though both training points keep their order.

**Follow-up** When does the midpoint map back exactly? A positive affine transformation preserves midpoint interpolation in exact arithmetic.

## 3. Can a node meet min_samples_split but still be unable to split?

A node with 12 observations meets a split minimum of 10. If each leaf must contain 7 observations, no pair of valid children exists. Repeated feature values can further restrict available cut points.

**Follow-up** Would 14 observations guarantee a split? No. The feature values may only permit a 6/8 partition or be entirely constant.

## 4. Can class weighting change the prediction without changing the leaf boundaries?

A fixed leaf contains nine negatives and one positive. With positive weight 12, its weighted positive share is 12/21, enough to win. Changing weights during fitting can also change which splits are selected.

**Follow-up** Is 12/21 an estimate of the raw event frequency? The observed frequency was 1/10. Validate weighted model scores on representative data.

## 5. Do pre-pruning and post-pruning visit the same candidate trees?

A depth limit can prevent a weak intermediate split that enables strong descendants. Cost-complexity pruning first considers a grown tree and trades subtree impurity against leaf count. A useful descendant can justify keeping its ancestor.

**Follow-up** Where should you choose the pruning penalty? On validation folds, reserving a separate set for the final performance estimate.

## Further reading

- [Decision-tree splitting, pruning and practical limitations](https://scikit-learn.org/stable/modules/tree.html)
- [Interpreting held-out permutation scores](https://scikit-learn.org/stable/modules/permutation_importance.html)
