# Gradient boosting · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](14_From_Scratch/boost.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Can the tree fit one target but output a different value in its leaf?

Yes. Under absolute loss the split targets can be signs of residuals. For residuals [1,2,30] all signs are +1. The optimal constant adjustment in the region is the median 2, while the average sign is 1.

**Follow-up** What would squared loss choose? The mean residual is 11. Compare the local methods `_direction` and `_step`.

## 2. Why can a binary classification leaf output more than one?

Leaf values update logits. For two positives at p=.5, the sum of y−p is 1 and summed curvature is .5. A Newton step is 2. At rate .5 the score moves from 0 to 1, giving probability about .731.

**Follow-up** What fails if you add the step directly to probabilities? The update can leave [0,1] and no longer matches the derivative used in training.

## 3. Does halving the learning rate and doubling the trees preserve the model?

Even if every correction perfectly predicts the remaining error, two rounds at .5 leave .5²=.25 of it. Four rounds at .25 leave .75⁴≈.316. Changing the rate also changes later tree targets and partitions.

**Follow-up** What comparison would be fair? Compare full validation curves on a shared split with a sufficient round budget for each rate.

## 4. Can extra boosting stages fix XOR if every learner is a stump?

A sum of stumps is additive across individual features. For binary inputs its four scores satisfy F00+F11=F01+F10. A single threshold cannot put both diagonal cases strictly below and both off-diagonal cases strictly above it.

**Follow-up** What change adds the missing structure? A depth-two path or an explicit interaction term can represent XOR.

## 5. Do the 5th and 95th quantile models guarantee 90% coverage?

Those are target conditional quantiles. With estimated models, actual coverage may vary across groups and lower estimates can even exceed upper estimates. On 100 held-out rows, 82 inside the bounds means 82% empirical coverage.

**Follow-up** What else do you report? Interval width, crossing rate and subgroup coverage. Very wide intervals can hide weak predictions.

## Further reading

- [Gradient boosting, loss functions and training stages](https://scikit-learn.org/stable/modules/ensemble.html)
- [Quantile prediction intervals and coverage](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html)
