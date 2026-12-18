# 10 · Learning rate and stage count

The shrinkage η determines how much of a fitted correction survives. If a leaf repeatedly corrects the same residual perfectly, the remaining error is r₀(1−η)ᴹ after M stages. For r₀=10, ten stages at η=0.1 leave about 3.49. Two stages at η=0.5 leave 2.5. Real trees change their splits, so holding ηM constant cannot guarantee equivalent models.

`n_estimators` caps stages. A low rate with too few trees can underfit. Many high-capacity stages can continue improving training error as validation loss climbs. Evaluate each stage using `staged_predict` on a validation split.

![Training and validation curves](../../outputs/visualizations/regularization.png)

In [classic.py](../../sklearn/classic.py), the lowest validation errors occurred at stages 120, 97 and 17 for rates 0.01, 0.1 and 0.5. The first minimum is at the search boundary. Extend that curve before calling it optimal.

**Early stopping** monitors progress and stops adding rounds when improvement falls below a tolerance for a patience window. It regularizes path length and saves work. It may stop after the best stage. To recover the exact minimum, record the best validation stage and refit that many rounds. Keep a final test set separate.

A schedule uses ηₘ per stage, often decreasing it for fine adjustments. A custom implementation must store every ηₘ so inference replays training correctly.

## Practice

For rate 0.2, calculate how many perfect corrections reduce 10 below 1. Verify that the answer is 11. Compare validation curves using the same split.

[Module guide](../../README.md) · [Next lesson](../11_Regularization/README.md)
