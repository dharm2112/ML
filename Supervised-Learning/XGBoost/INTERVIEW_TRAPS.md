# XGBoost · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](20_From_Scratch/newton.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Why can a four-row dataset fail to split despite perfect separation?

For logistic loss at p=.5, each row supplies curvature .25. A two-versus-two split gives each child .5. With min_child_weight=1 both fail the minimum. The same two squared-loss rows would supply curvature 2.

**Follow-up** How do you verify the diagnosis? Check child Hessian sums before adjusting depth or gamma. For this example test a minimum no greater than .5.

## 2. Can duplicating training rows change leaf weights even when the data distribution stays identical?

For G=6, H=2 and λ=1, the Newton weight is −6/3=−2. Duplicating all rows gives −12/5=−2.4. The penalty is now smaller relative to the loss.

**Follow-up** What preserves the original paper objective up to a constant? Double the summed-loss penalties λ, α and γ and scale minimum child weight too, assuming identical candidates and no sampling.

## 3. Why might your hand-calculated gain be half the tree dump value?

The paper writes a one-half factor in the quadratic improvement. With child gradients ±6, Hessians 2 and λ=1, the paper reduction is 12 before gamma. A report using the unhalved improvement shows 24 for the same partition.

**Follow-up** How do you debug a mismatch? First match the base score, objective and child statistics with gamma zero. Then verify gain conventions before setting a split penalty.

## 4. Why can native and wrapper predictions differ after early stopping?

A wrapper can automatically use the best iteration while a native booster retains additional patience rounds. Best iteration 21 means the first 22 rounds. Compare native predictions using `iteration_range=(0,22)` with the same inputs and link.

**Follow-up** How can you package only those rounds? Slice the tree booster before saving and check reload parity in [the API demo](22_Native_API/apis.py).

## 5. Why can converting a dense table to a sparse matrix change a prediction?

A dense numeric zero can route by the threshold. When conversion omits zeros, absent sparse entries in a tree booster follow the learned missing branch. A split at .5 with missing routed right sends an observed 0 left and an omitted value right.

**Follow-up** What belongs in a deployment regression test? Score explicit zero, missing and positive rows through the exact training and serving representations.

## Further reading

- [Regularized tree objective and gain](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
- [Prediction ranges, early stopping and margins](https://xgboost.readthedocs.io/en/stable/prediction.html)
- [Sparse inputs and missing values](https://xgboost.readthedocs.io/en/stable/faq.html)
