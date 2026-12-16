# 12 · Classification from margins

Start with [0,0,1,1] and base probability .5. Log odds are zero. The sigmoid p=1/(1+exp(−z)) returns .5. Binary loss is .693 per row. Gradients are [.5,.5,−.5,−.5] and all Hessians are .25.

A middle split has left (G,H)=(1,.5) and right (−1,.5). With λ=.5 each leaf contributes a unit step in opposite directions. The paper gain is .5(1+1)=1. Set min_child_weight at most .5 to permit these leaves. At rate .5 the new probabilities are .378 and .622. Threshold .5 separates the classes, while .7 labels all rows negative.

## Three or more classes

With raw scores [0,log 2,0], exponentiating and dividing by 4 gives [.25,.5,.25]. Native `multi:softprob` jointly optimizes classes and returns distributions. `multi:softmax` returns winners from the native predictor. One-vs-rest fits separate binary problems then normalizes for single-label probabilities. In [the Iris demo](../22_Native_API/apis.py) both approaches scored 35/38, yet gave different probability vectors.

`scale_pos_weight` changes positive-class influence. Per-row sample weights can encode varying costs. Weight 3 multiplies a positive row’s g=−.5 and h=.25 into −1.5 and .75. Reassess calibration and thresholds on representative validation rows. See [the fraud experiment](../23_Projects/projects.py).

## Practice

Repeat the hand example with λ=1. Calculate the new probabilities and inspect the change in confidence. Explain why the default minimum child weight can block the split.

[Course guide](../README.md) · [Next lesson](../13_Hyperparameters/lesson.md)
