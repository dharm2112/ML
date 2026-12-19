# 12 · Algorithm Internals

**Goal** — Estimate training and prediction cost.

The [reference loop](../../from-scratch/boost.py) follows this pseudocode.

```text
initialize uniform weights
repeat up to T times
    choose a weighted stump and compute error
    reject a chance stump
    compute a finite vote and save the rule
    multiply weights by exponential factors and normalize
    stop on zero error
for each new row
    sum signed votes and return +1 for a tie
```

With N rows and d features the exhaustive implementation scans N rows per cut, costing O(TdN²) in the worst case. Presorting once and scanning cumulative class weights reduces this to O(dN log N + TdN). Prediction uses T comparisons per row. Keeping weight history for teaching costs O(TN).

The code caps the log at machine precision for perfect fits. For long runs, maintain log weights and subtract log-sum-exp before exponentiating to reduce underflow.

## Practice

For 100 trees and 500 new rows, count stump comparisons. Which history can be discarded after fitting?

[Module guide](../../README.md) · [Previous lesson](../11_Decision_Stump_Selection/README.md) · [Next lesson](../13_AdaBoost_Variants/README.md)
