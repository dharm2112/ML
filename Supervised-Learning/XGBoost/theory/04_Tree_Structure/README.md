# 4 · Route a row through the ensemble

A tree is a routing rule q and a table of T leaf weights. Its output f(x)=w[q(x)]. Internal nodes select children. Terminal nodes hold real corrections. Depth counts the number of edges on a path from the root.

```text
             x < 2
           /       \
    leaf 0          leaf 1
      -2               +2
```

For x values 0,1,2,3 the rule selects [0,0,1,1]. With initial 6 and shrinkage .5 the predictions are [5,5,7,7]. If the second tree contributes a further −.25 to row zero, the total becomes 4.75. Three depth-two binary trees can have at most 3 × 4 = 12 terminal weights. A single prediction visits just one leaf per tree.

## Read the trained tree

In [the comparison dump](../../outputs/comparison.json) the first test is f0 < 0.09434. At −3, take child 1 then child 3. The stored contribution is about −0.1042. With a missing first feature, the root sends the row to child 2. Dumped tree weights already include learning-rate scaling. In [the NumPy code](../../from-scratch/newton.py), Node stores the unscaled value and margin applies the rate once.

## Practice

Trace x = 0.5 through the actual first tree. Identify the terminal ID and contribution. Check that you reach leaf 5 with about +0.0443.

[Course guide](../../README.md) · [Next lesson](../05_Regularization/README.md)
