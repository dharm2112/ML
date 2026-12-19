# AdaBoost interview traps

## 1. Does the next tree see only mistakes?

All rows with positive weight remain eligible. In [round two](theory/10_Complete_Mathematical_Dry_Run/README.md) one mistake has half the mass and the four correct rows share the rest.

**Follow-up** — With a learning rate of 0.5, the same mistake gets one third of the mass.

## 2. Can a useful stump miss three of five rows?

Yes. The third stump misses three rows whose combined weight is only 3/14. Count weighted mistakes before comparing the rule with chance.

**Follow-up** — A binary rule with weighted error 0.6 can be inverted to get 0.4.

## 3. Why does scikit-learn print twice my vote?

Binary SAMME uses full log odds and updates only mistakes. Dividing the classical update by its correct-row factor gives the same ratio exp(2α). The normalized distributions match for identical rules.

**Follow-up** — Weighted Gini and weighted classification error can still select different rules.

## 4. Is error above 50% always fatal?

For ten-class SAMME, a learner with 60% error beats the 90% uniform-guess error. Its vote is ln(6). M1 has a stricter threshold.

**Follow-up** — For binary classes, exactly 50% gives a zero vote.

## 5. Does a large vote guarantee a trustworthy probability?

A vote reflects performance on a changing training distribution. Check calibration on independent validation data before interpreting scores as probabilities.

**Follow-up** — ROC-AUC can stay unchanged under a strictly increasing score transformation while calibration changes.

[Interview questions](theory/interview.md) · [Module guide](README.md)
