# 11 Real World Projects

**Goal** — Segment customers, flag transactions and group images.

## 1. Customer profiles

Aggregate 2,178 simulated purchases into 240 profiles with days since last order, number of orders and total spend. Fit K-Means and GMM on the same standardized features. In [the customer table](../../outputs/customers.csv) nine customers have a largest posterior below 0.9. Sort by confidence to see where retaining two possible segments could help.

Agreement between the hard partitions is ARI 0.796. Integer labels are arbitrary across models. A GMM label of 2 and K-Means label of 2 need not describe the same customers. This descriptive experiment uses everyone. The production exercise uses a separate holdout.

## 2. Unusual transactions

[Project code](../../examples/projects.py) splits 300 simulated events into 180 fit, 60 calibration and 60 test rows. Fit a median imputer, robust scaler and diagonal mixture using amount, daily transaction count and distance. Set a cutoff at the calibration fifth percentile of log density, about −5.893. The flag column stays outside the model.

[Seven alerts](../../outputs/alerts.csv) caught both simulated positives, with five false alarms. Precision is 2/7 ≈ 29% and recall is 2/2. Two positive examples provide very little evidence for future recall. A fifth percentile calibration rule does not guarantee a 5% alert rate on a fresh sample.

## 3. Image groups

Flatten 8 × 8 grayscale digits, use 20 principal components and fit ten diagonal Gaussians. Keep the [posterior matrix](../../outputs/digits.csv). The [gallery](../../outputs/visualizations/digits.png) ranks images by posterior for each component. ARI against digit labels is 0.620. Similar strokes can matter more than the digit name.

**Practice.** Find a digit with a nearly tied posterior. Compare it visually to the top images from both components. Describe the common shape without using its known label.

[Previous lesson](../10_Data_Preprocessing/README.md) · [Module guide](../../README.md) · [Next lesson](../12_Visualization/README.md)
