# LightGBM interview traps

## 1. Does num_leaves=31 produce a balanced depth-five tree?

A binary tree with depth five has at most 32 leaves. A leaf-wise tree can spend its splits on one branch. With no depth cap a 31-leaf chain can reach depth 30.

**Follow-up** — With max_depth=3, only eight leaves fit. See [growth strategies](theory/04_Tree_Growth_Strategies/README.md).

## 2. Does bagging_fraction=0.7 activate sampling by itself?

Ordinary bagging also needs a positive bagging_freq. GOSS is a separate sampling strategy that prioritizes high gradient magnitudes.

**Follow-up** — For top_rate=0.2 and other_rate=0.1, the small-row factor is eight. [Derive it](theory/09_GOSS/README.md).

## 3. Are numeric category codes enough?

A numeric column allows ordered threshold cuts. Mark it categorical to search category partitions. Save the vocabulary to prevent code swaps at inference.

**Follow-up** — Negative category codes become missing. The [service](production/churn.py) rejects unknown strings before encoding.

## 4. Does class weighting choose a deployment threshold?

Weights change the fitted objective. A threshold turns a score into an action. Tune the cutoff on validation data and assess calibration separately.

**Follow-up** — Our [fraud experiment](outputs/projects.json) added one test false alarm after validation tuning. Three validation positives give a noisy estimate.

## 5. Should SHAP values add to predict_proba?

For the native binary model the baseline and contributions sum to the raw logit. Apply the sigmoid once after summation. The [training code](production/churn.py) verifies this identity against raw scores.

**Follow-up** — Mean absolute contribution measures prediction impact, while gain sums improvements at splits. Neither establishes causality.

[Interview practice](theory/interview.md) · [Module guide](README.md)
