# 10 · Projects

**Goal** — Review three applied projects and a ranking exercise.

Run from CatBoost using the [setup guide](../../README.md#quick-start).

| Project | Command | Result |
|---|---|---|
| Customer churn | `python production/churn.py` | [ROC-AUC 0.849](../../outputs/churn.json), recall 0.387 at cutoff 0.5 |
| House prices | `python sklearn/projects.py` | [RMSE 6.10 lakhs](../../outputs/projects.json) on 20 houses |
| Card fraud | Same project script | AP 0.233 and ROC-AUC 0.931 on 100 transactions |

## Fraud threshold investigation

Split the original 300 training rows into 210 fit and 90 validation examples. Eight fit positives give a positive weight of 202/8=25.25. Only three validation positives inform the F1-maximizing cutoff of 0.297. Freeze it before opening the 100-row test set.

At 0.5 the model flagged two real cases and six false alarms. The tuned threshold caught the same two cases and produced eight false alarms. F1 fell from 0.364 to 0.308. An alert budget and additional validation positives would make threshold selection more informative.

## Extra task — search ranking

CatBoostRanker receives a Pool with contiguous group IDs. QueryRMSE centers residuals within each query. The example creates 60 training queries and 20 independent test queries with five documents each. NDCG@3 compares the discounted top three relevance scores with their ideal order. The synthetic result was 0.983. Keep documents from the same query together when splitting.

## Check the calculation

```python
print(2/(2+6), 2/(2+8), 2/3)
```

Precision fell from 25% to 20% while recall stayed at two thirds.

[Explore the implementation](../../sklearn/projects.py)

## Practice

Why does a high ROC-AUC coexist with low alert precision on rare events?

[Module guide](../../README.md) · [Previous lesson](../09_Advanced_Concepts/README.md) · [Next lesson](../11_Production/README.md)
