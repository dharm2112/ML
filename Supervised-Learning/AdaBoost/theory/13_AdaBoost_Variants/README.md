# 13 · AdaBoost Variants

**Goal** — Choose a variant by prediction type.

| Variant | What a stage contributes |
|---|---|
| Discrete binary | A sign times a global half-log odds vote |
| AdaBoost.M1 | A class vote requiring weighted error below 0.5, even with many classes |
| Real AdaBoost | A local confidence score, often half the log odds in each leaf |
| Gentle AdaBoost | A weighted least-squares fit to signed labels, with softer updates |
| SAMME | A discrete vote adjusted for the number of classes |
| SAMME.R | Historical multiclass updates based on centered log probabilities |
| AdaBoost.R2 | A numeric prediction combined by weighted median |

A leaf estimating P(+)=0.8 gives a Real score of 0.5 ln(4) ≈ 0.693. At 0.5 it contributes zero. Clip probabilities away from 0 and 1 before logs. The [classifier factory](../../production/loan.py) uses discrete SAMME across supported versions.

## Practice

Which variant uses local confidence? Explain why a single global vote cannot express two different leaf confidences.

[Module guide](../../README.md) · [Previous lesson](../12_Algorithm_Internals/README.md) · [Next lesson](../14_Multiclass_AdaBoost/README.md)
