# 3 · Decision Stumps

**Goal** — Construct a one-split tree.

Use one feature x = [1,2,3,4,5] and labels [−,−,+,−,+]. Sort the feature and try midpoints between distinct values. For each leaf, choose the class with greater total weight.

At 2.5, the left leaf contains two negatives. The right leaf contains two positives and one negative. Predicting − on the left and + on the right misses only row 4. At 4.5, predicting − then + misses row 3. Both cost 0.2 initially.

Give row 4 weight 0.5 and each other row 0.125. The right leaf at 2.5 now favors negative. The 4.5 cut still misses only row 3, at cost 0.125. Inspect the two orientations in [stump](../../from-scratch/boost.py).

## Practice

Try the cut at 3.5. Which class wins each leaf under the new weights?

[Module guide](../../README.md) · [Previous lesson](../02_Ensemble_Learning/README.md) · [Next lesson](../04_AdaBoost_Workflow/README.md)
