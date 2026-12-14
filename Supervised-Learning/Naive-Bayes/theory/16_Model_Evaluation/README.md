# 16 · Evaluate decisions and confidence

The tuned spam matrix has true classes in rows and predictions in columns, ordered ham then spam. It contains TN = 8, FP = 1, FN = 0, TP = 3. Accuracy is 11/12. Spam precision is 3/4, recall is 3/3 and F1 is 2TP/(2TP+FP+FN) = 6/7. Macro F1 averages class F1 values equally. Weighted F1 weights by support.

![Count baseline and unseen message](../../outputs/visualizations/spam.png)

The tuned pipeline flagged “Are you free for dinner tonight”. The log likelihood ratio for “free” added about 1.63 to spam log odds. An entirely unknown message falls back to the fitted prior. Inspect [the tuned report](../../outputs/metrics.json) separately from the add-one baseline above.

## Ranking and calibration

ROC plots recall against false positive rate across thresholds. Precision–recall plots how many flagged rows are correct as recall grows. Its baseline depends on prevalence. Average precision weights precision by increases in recall. ROC-AUC measures ranking, so perfect ranking can coexist with a threshold error.

![ROC and precision versus recall](../../outputs/visualizations/ranking.png)

Log loss averages −log(probability assigned to the truth). A wrong prediction assigning 0.01 to the truth costs 4.605. Sigmoid calibration learns a score-to-probability mapping on held-out folds. Wisconsin log loss fell from 0.346 to 0.206 while both models missed eight malignant rows.

## Optimize on training folds

Stratified folds preserve approximate class proportions. GridSearchCV tries all eight spam settings. RandomizedSearchCV samples six sentiment settings inside outer training folds. Compare fold variability and choose thresholds on validation data before the final test. A persistent train–validation gap suggests variance. Two low plateauing curves suggest a representation problem.

![Learning curves with one standard deviation bands](../../outputs/visualizations/learning.png)

## Try it yourself

Compute the always-ham accuracy and spam recall. Design a validation objective if discarding real mail costs ten times as much as delivering spam.

[Module guide](../../README.md) · [Next lesson](../17_Advanced_Concepts/README.md)
