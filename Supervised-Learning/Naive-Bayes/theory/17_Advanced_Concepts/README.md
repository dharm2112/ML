# 17 · Dependence, streaming and calibration

Two correlated features can push a correct classification toward excessive confidence. Check correlations within classes, remove redundant columns and compare held-out log loss. A phrase feature can represent a dependency such as “not good”. Keeping every overlapping unigram and bigram may also duplicate evidence.

## Learning in batches

[advanced.py](../../examples/advanced.py) reads eight rows at a time. A fixed hash space prevents a word’s index changing between batches. Nonnegative hashing preserves the count assumption. Collisions trade interpretability for bounded storage. Supply all possible labels on the first partial_fit even if the batch contains only ham.

A spam weight of two turns 12 spam documents into 24 effective observations against 36 ham. The estimated prior becomes 24/60 = 0.4. Weighting also changes feature counts relative to smoothing. Specifying just a prior leaves those counts untouched. Accumulating statistics indefinitely gives old observations lasting influence. For changing traffic compare rolling validation windows and periodically retrain.

## Beyond labeled data

In a generative model one can sample a class, then draw features from its conditional distributions. A Bayesian network represents this with arrows from the class to each feature. A tree-augmented model permits an extra feature parent, increasing the number of conditional tables.

Semi-supervised EM starts with labeled estimates. In the E-step compute fractional memberships for unlabeled rows. In the M-step update counts using those weights plus the labeled counts. Repeat until stable. Incorrect distribution assumptions can reinforce errors. Retain a separate labeled validation set.

## Try it yourself

Compare the streaming counts with and without sample weights. Explain why early batches give zero spam prior despite smoothing of token probabilities.

[Module guide](../../README.md) · [Next lesson](../18_Production_Projects_Interviews/README.md)
