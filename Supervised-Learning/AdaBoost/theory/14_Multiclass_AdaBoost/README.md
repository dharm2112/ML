# 14 · Multiclass AdaBoost

**Goal** — Calculate a SAMME vote.

Encode K classes as distinct IDs. Each learner chooses one ID. Random uniform guessing succeeds with probability 1/K, so a useful learner needs ε < 1−1/K.

SAMME uses a vote equal to the log of correct-to-error odds relative to chance. Chance odds are 1/(K−1), giving α = ln((1−ε)/ε) + ln(K−1). Multiply missed weights by exp(α), leave correct ones unchanged and normalize.

For K = 3 and ε = 0.6 the vote is ln(4/3) ≈ 0.288. If two other learners vote B with weights 0.12 and 0.14, a single A vote of 0.288 wins. Sum by class and select the largest total. Taking the sign of class IDs would impose a meaningless order.

For K = 2 this vote doubles the classical α. Scaling both classical update factors by exp(α) shows why normalized weights match.

## Practice

Check the first digit learner's error and vote in [projects.json](../../outputs/projects.json) using K = 10.

[Module guide](../../README.md) · [Previous lesson](../13_AdaBoost_Variants/README.md) · [Next lesson](../15_AdaBoost_Regression/README.md)
