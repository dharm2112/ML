# 1 · One dataset, three ensembles

Run `python examples/compare.py` from the module directory after [setup](../../README.md). The script holds out every fourth point on a noisy sine curve. Each model sees the same 120 training rows and predicts the same 40 unseen rows with 30 trees of maximum depth two.

![Predictions from one, five and thirty trees](../../outputs/visualizations/stages.png)

| Learner | What each tree fits | Held-out mean absolute error |
|---|---|---:|
| Random forest | Original targets on bootstrap samples | 0.175 |
| Classic gradient boosting | Corrections to the running estimate | 0.093 |
| XGBoost | Corrections scored with gradients, curvature and regularization | 0.091 |

Open [the first trees and predictions](../../outputs/comparison.json). At x = −3 the final XGBoost estimate is −0.276 and the observation is −0.105. That row contributes about 0.171 absolute error. The small average difference between the two boosted fits on this toy curve gives little evidence about other datasets.

## Why Extreme Gradient Boosting exists

A single tree partitions inputs into regions. A shallow one often leaves systematic errors. Boosting turns many weak rules into a stronger model by making successive rules depend on earlier scores. AdaBoost adapts example weights. Gradient tree boosting fits continuous changes to predictions, including when the labels are classes.

[Chen and Guestrin’s 2016 paper](https://arxiv.org/abs/1603.02754) connects a regularized objective with sparse split search, weighted quantile summaries and cache-conscious computation. Trace the architecture from input matrix to raw scores, objective derivatives, candidate splits, leaf weights and updated scores. The final link yields prices, probabilities or ranking scores.

Try this on structured data with nonlinear interactions. Benchmark against a simple baseline when samples are scarce. Flat predictions beyond known split ranges, sequential rounds and sensitivity to leakage are important limitations.

## Practice

Open [compare.py](../../examples/compare.py). Change depth from two to one and rerun. Identify one interval where averaging stabilizes predictions and one where adding corrections helps.

[Course guide](../../README.md) · [Next lesson](../02_Gradient_Boosting_Revision/README.md)
