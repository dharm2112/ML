# 21 · Overfitting And Limitations

**Goal** — Diagnose noise, imbalance and excessive depth.

If train and validation scores both stay low, inspect feature quality and try deeper rules. A widening gap suggests high variance. Compare fewer rounds, larger leaves and smaller steps on the same folds.

Imagine a duplicate observation with conflicting labels. Every deterministic stump must miss one copy. The updates repeatedly direct mass toward an impossible case. Extreme observations and mislabeled rows deserve review before increasing capacity.

With 1% positives an always-negative rule gets 99% accuracy. Examine precision and recall, try class-aware initial weights and validate the operating threshold separately. Prefer alternatives when labels are very noisy, training must parallelize across trees, or calibrated probabilities are essential and calibration data are scarce.

## Practice

Flip every tenth training label in a copy of the [curve experiment](../../examples/curves.py). Keep validation labels unchanged and compare the gaps.

[Module guide](../../README.md) · [Previous lesson](../20_Model_Evaluation/README.md) · [Next lesson](../22_Advanced_Theory/README.md)
