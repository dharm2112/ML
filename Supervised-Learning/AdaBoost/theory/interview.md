# AdaBoost interview practice

Cover the answer column and reproduce one answer per section using the [learning path](../README.md#learning-path).

## Theory

| Question | Answer |
|---|---|
| Why train sequentially? | The previous rule determines the next distribution. |
| Can the same stump return later? | Yes. Later updates can make its error fall below chance again. |
| Where is the adaptation at inference? | The learned rules and votes are fixed. Adaptation happened during fitting. |
| Why can stumps struggle with XOR? | On balanced XOR each single-feature split has chance accuracy. |
| How does gradient boosting relate? | Both add learners sequentially. Classical AdaBoost minimizes exponential loss through reweighting. |

## Mathematics

| Question | Answer |
|---|---|
| Why use signed labels? | Multiplication encodes agreement as +1 and disagreement as −1. |
| What if error is 0.1? | The vote is half ln 9, about 1.099. |
| How do mistake odds change? | Multiply by exp(2α). |
| Why normalize? | A common factor preserves relative importance and makes weighted error a probability. |
| What is Z at error 0.1? | Twice the square root of 0.09 gives 0.6 at the exact step. |

## Coding

| Question | Answer |
|---|---|
| How do you handle identical feature values? | Evaluate thresholds between distinct values and include a constant rule. |
| How can you speed up a stump search? | Cache sorted indices and scan weighted cumulative class counts. |
| How do you prevent log zero? | Branch on a perfect fit and cap the stored vote. |
| Why inspect len(estimators_)? | Early stopping can leave unused entries in the error and weight arrays. |
| How do you test persistence? | Compare predictions on a fixed batch before and after loading in a fresh process. |

## Scenarios

| Question | Answer |
|---|---|
| Training accuracy rises while validation falls. What next? | Compare earlier stages on validation and inspect noisy examples. |
| Every positive is missed. What should you inspect? | Check support, label encoding, precision-recall behavior and threshold selection. |
| Why might housing predictions resist one extreme tree? | R2 uses a weighted median. A small extreme vote may leave the median unchanged. |
| Inputs drift before labels arrive. What can you conclude? | The data mix changed. Performance degradation still needs outcome evidence. |
| Is the fastest single benchmark run decisive? | Repeat on fixed hardware with comparable budgets and measure variation. |

[Review traps](../INTERVIEW_TRAPS.md)
