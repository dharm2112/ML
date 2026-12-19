# 1 · Introduction

**Goal** — Explain adaptive learning without formulas.

Imagine ten students taking a practice exam. A tutor makes a first pass using one question about study time. For the next pass, mistakes count more. A second tutor might ask about attendance instead. Every tutor still votes, and tutors with fewer weighted mistakes receive more say.

A decision stump asks one yes-or-no question. A weak learner only needs a small advantage over guessing on the current weighted binary task. A strong ensemble can emerge when later learners correct different errors. A mislabeled example can attract attention long after the useful patterns have been learned.

Freund and Schapire introduced AdaBoost in the 1990s to turn a sequence of weak rules into a strong classifier. An early application was selecting visual features for face detection. Here we will recognize handwritten digits.

| Method | How learners differ | Combination |
|---|---|---|
| Bagging | Independent bootstrap samples | Average or vote |
| Random Forest | Bootstrap samples and random feature subsets at splits | Average or vote |
| AdaBoost | Sequential changes in example weights | Reliability-weighted vote |
| Gradient Boosting | Sequential fits to negative loss gradients | Add scaled corrections |

![Sample weights](../../outputs/visualizations/weights.png)

Follow column four. Its weight rises after the first mistake and falls after a correct prediction.

## Practice

Explain to another student why the fourth example can matter as much as all four others together.

[Module guide](../../README.md) · [Next lesson](../02_Ensemble_Learning/README.md)
