# 28 · Production Projects Interviews

**Goal** — Ship a local service and review four projects.

| Task | Evidence | Check before relying on it |
|---|---|---|
| [Housing](../../outputs/projects.json) | L2 RMSE 6.51 lakhs, R² 0.949 | Only 20 test rows |
| [Fraud](../../outputs/projects.json) | AP 0.679 | Three test positives |
| [Churn](../../outputs/churn.json) | Log loss 0.491 | Check calibration and changes in plan mix |
| [Ranking](../../outputs/projects.json) | NDCG@3 0.962 | Synthetic queries have a simple relevance rule |

Follow the [FastAPI and Docker guide](../../production/README.md). Validate records before scoring. Monitor latency and shifts in missingness and contract mix. Compare delayed outcomes with earlier cohorts before diagnosing degradation. Keep model metadata and tree files together for rollback.

Complete the [coding and math questions](../interview.md) and [interview traps](../../INTERVIEW_TRAPS.md).

## Check the calculation

```python
print(14/(14+17), 14/(14+8))
```

About 45% recall and 64% precision for churn at threshold 0.5.

[Explore the implementation](../../production/api.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

What would you measure before changing the alert threshold?

[Module guide](../../README.md) · [Previous lesson](../27_Performance_And_Benchmarking/README.md) · [Interview questions](../interview.md)
