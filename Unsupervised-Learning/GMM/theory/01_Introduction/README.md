# 01 Introduction

**Goal** — Explain what a posterior probability means.

Imagine two kinds of customers. One group orders often and spends little per visit. Another orders occasionally and spends more. A person near the overlap could plausibly come from either group.

A **probability distribution** describes how likely different outcomes are. A continuous distribution assigns probabilities to intervals by the area under its density curve. A Gaussian is a symmetric bell curve with a location (mean) and spread (standard deviation). A mixture combines several such curves.

## A story for generating observations

1. Draw a hidden component, such as A with probability 0.7 or B with probability 0.3.
2. Draw the customer's features from that component's Gaussian.
3. Keep the features and hide the component identity.

Fitting tries to recover the distributions from many rows. For a new row the model works backwards. If both Gaussians give it the same density, its posterior probabilities are 0.7 and 0.3. If B gives it four times the density of A, B's share becomes 1.2 / (0.7 + 1.2) ≈ 63%.

**Soft clustering** retains both values. A hard assignment keeps only the winner. K-Means uses the nearest center, while a GMM also accounts for spread, orientation and how common each component is.

Mixtures support segmentation, unusual-event screening and grouping image features. They require a model for the shapes and a component count. One curved population may need several Gaussians.

**Try it.** Compare [0.51, 0.49] with [0.99, 0.01]. What information disappears if both become component 0?

[Open the notebook](density.ipynb)

[Module guide](../../README.md) · [Next lesson](../02_Internal_Working/README.md)
