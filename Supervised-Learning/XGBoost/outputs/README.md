# XGBoost results

Use the [experiment commands](../examples/README.md) to reproduce these snapshots. The scripts save charts under [visualizations](visualizations/) and keep tabular outputs in this folder.

| Run | Results |
|---|---|
| Ensemble comparison | [First trees and predictions](comparison.json) · [Stage predictions](visualizations/stages.png) |
| Split search | [Weighted bins](visualizations/bins.png) |
| Sampling and penalties | [Validation scores](experiments.json) · [Learning curves](visualizations/curves.png) |
| Hardware benchmark | [Training time, prediction time and traced memory](benchmark.json) |
| Four projects | [Evaluation metrics](projects.json) · [Fraud precision and recall](visualizations/fraud.png) |
| Churn explanation | [Feature contributions](importance.json) · [SHAP plots](visualizations/shap.png) |
| Batch prediction | [Probabilities and labels](batch.csv) in input order from the [prediction command](../production/README.md) |

The CPU-only benchmark replaces the previous GPU results. Preserve a copy before rerunning if you need the original timings.
