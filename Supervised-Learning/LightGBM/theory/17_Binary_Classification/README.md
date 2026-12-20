# 17 · Binary Classification

**Goal** — Select a fraud threshold on validation rows.

For label y and probability p, binary log loss is −y ln p−(1−y)ln(1−p). A positive class weight multiplies its gradient and Hessian. The training fold has 8 positives among 210 examples. A starting scale_pos_weight is 202/8. Use either this setting or is_unbalance. Weighting may distort probability calibration.

The fraud example maximizes F1 on validation scores, then freezes the threshold. Only three validation positives informed the selected 0.182 cutoff. On the test set it caught two positives and raised one false alarm. At 0.5 it caught the same two with zero false alarms.

## Check the calculation

```python
print(2*2/(2*2+1+1), 2*2/(2*2+0+1))
```

Test F1 falls from 0.80 to about 0.67 at the tuned cutoff.

[Explore the implementation](../../sklearn/projects.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why should you resist choosing the cutoff again on the test rows?

[Module guide](../../README.md) · [Previous lesson](../16_Regression/README.md) · [Next lesson](../18_Multiclass_Classification/README.md)
