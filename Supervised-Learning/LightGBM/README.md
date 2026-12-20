# LightGBM · Light Gradient Boosting Machine

Build a histogram tree by hand, trace how it chooses a leaf and test the same ideas on housing, fraud, churn and search ranking.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 from the repository root in PowerShell. Skip environment creation if you already have one.

```powershell
Set-Location Supervised-Learning/LightGBM
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r production/requirements.txt
python from-scratch/histogram.py
python examples/internals.py
```

The first script should print gain 12 and predictions [5, 5, 7, 7]. Keep LightGBM as your working directory. If activation is unavailable, use `.\.venv\Scripts\python.exe` in place of `python`.

## Core idea

Four houses sell for 2, 4, 8 and 10 units. Start at their mean of 6. For half squared loss the gradients are 4, 2, −2 and −4. Group the first pair and the last pair. Their sums are 6 and −6. Each group has curvature 2. With L2 penalty 1, divide the negative sums by 3. Take a half step to get predictions 5 and 7.

![Gradient sums before and after binning](outputs/visualizations/bins.png)

[Derive the gain](theory/07_Leaf_Weight_And_Split_Gain/README.md) and compare it with [the NumPy implementation](from-scratch/histogram.py).

| Earlier model | Connection to LightGBM |
|---|---|
| [Random Forest](../Random-Forest/README.md) | Forest trees can train independently. Boosted trees update a shared score sequentially. |
| [Gradient Boosting](../Gradient-Boosting/README.md) | Both fit additive corrections. LightGBM searches binned statistics and expands the most promising leaf. |
| [AdaBoost](../AdaBoost/README.md) | Classical AdaBoost increases the weights of mistakes. LightGBM uses objective derivatives. |
| [XGBoost](../XGBoost/README.md) | Both support histograms. Compare depth-wise and loss-guided settings with LightGBM's leaf-wise default. |
| CatBoost | Compare ordered categorical statistics with LightGBM's category partitions. The timing example uses numeric data only. |

## Learning path

Start with [the six phases](theory/README.md). Each lesson includes a runnable calculation and an interview exercise.

| # | Lesson | What you will practice |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Explain where training time goes |
| 2 | [Ensemble Learning](theory/02_Ensemble_Learning/README.md) | Trace an additive correction |
| 3 | [Architecture](theory/03_Architecture/README.md) | Follow one row through the training system |
| 4 | [Tree Growth Strategies](theory/04_Tree_Growth_Strategies/README.md) | Choose which leaf to expand |
| 5 | [Mathematical Foundations](theory/05_Mathematical_Foundations/README.md) | Derive the local objective |
| 6 | [Gradients And Hessians](theory/06_Gradients_And_Hessians/README.md) | Differentiate three losses |
| 7 | [Leaf Weight And Split Gain](theory/07_Leaf_Weight_And_Split_Gain/README.md) | Calculate leaf scores and split gain |
| 8 | [Histogram Algorithm](theory/08_Histogram_Algorithm/README.md) | Build and subtract histograms |
| 9 | [GOSS](theory/09_GOSS/README.md) | Derive GOSS compensation |
| 10 | [EFB](theory/10_EFB/README.md) | Bundle sparse features safely |
| 11 | [Leafwise Tree Construction](theory/11_Leafwise_Tree_Construction/README.md) | Enforce a leaf budget |
| 12 | [Missing And Sparse Values](theory/12_Missing_And_Sparse_Values/README.md) | Distinguish nulls and real zeros |
| 13 | [Feature Handling](theory/13_Feature_Handling/README.md) | Prepare features without leakage |
| 14 | [Regularization](theory/14_Regularization/README.md) | Diagnose high variance |
| 15 | [Sampling And Parallelization](theory/15_Sampling_And_Parallelization/README.md) | Separate sampling from parallel execution |
| 16 | [Regression](theory/16_Regression/README.md) | Choose a regression loss |
| 17 | [Binary Classification](theory/17_Binary_Classification/README.md) | Select a fraud threshold on validation rows |
| 18 | [Multiclass Classification](theory/18_Multiclass_Classification/README.md) | Compare softmax with one-versus-rest |
| 19 | [Ranking And Custom Objectives](theory/19_Ranking_And_Custom_Objectives/README.md) | Rank documents within queries |
| 20 | [Categorical Features](theory/20_Categorical_Features/README.md) | Route contract categories consistently |
| 21 | [Hyperparameters](theory/21_Hyperparameters/README.md) | Plan a small search budget |
| 22 | [From Scratch](theory/22_From_Scratch/README.md) | Read a complete NumPy booster |
| 23 | [Python API](theory/23_Python_API/README.md) | Use both Python interfaces |
| 24 | [Advanced Training](theory/24_Advanced_Training/README.md) | Compare random and adaptive search |
| 25 | [Evaluation And Explainability](theory/25_Evaluation_And_Explainability/README.md) | Explain one churn prediction |
| 26 | [Advanced Concepts](theory/26_Advanced_Concepts/README.md) | Test advanced training settings |
| 27 | [Performance And Benchmarking](theory/27_Performance_And_Benchmarking/README.md) | Benchmark speed and memory honestly |
| 28 | [Production Projects Interviews](theory/28_Production_Projects_Interviews/README.md) | Ship a local service and review four projects |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/README.md) | 28 lessons and interview practice |
| [from-scratch/](from-scratch/README.md) | NumPy regression trees and gain calculations |
| [sklearn/](sklearn/README.md) | Regression, classification, ranking and search |
| [examples/](examples/README.md) | Sampling, bundling, constraints, plots and benchmarks |
| [datasets/](datasets/README.md) | Data sources, schemas and partitions |
| [outputs/](outputs/README.md) | Evaluation reports and charts |
| [production/](production/README.md) | Native training, FastAPI, Docker and tests |

## Examples and visualizations

```powershell
python sklearn/projects.py
python sklearn/tune.py
python examples/advanced.py
python production/churn.py
python examples/plots.py
```

![Churn early stopping and SHAP](outputs/visualizations/churn.png)

Compare the [four project results](theory/28_Production_Projects_Interviews/README.md) with the [saved reports](outputs/README.md). Only the CPU benchmark requires two additional libraries.

```powershell
python -m pip install -r production/benchmark.txt
python examples/benchmark.py
```

## Production and testing

```powershell
python production/churn.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

The first command rebuilds local model files. The server runs until Ctrl+C. See the [service guide](production/README.md) for example requests and Docker instructions. These small teaching datasets cannot establish deployment readiness.

## Interview preparation

Try [five interview traps](INTERVIEW_TRAPS.md), then work through [questions with answers](theory/interview.md). Explain why gain and SHAP can rank the same features differently.

## References

- [Ke et al., LightGBM, A Highly Efficient Gradient Boosting Decision Tree, NeurIPS 2017](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)
- [Official features](https://lightgbm.readthedocs.io/en/stable/Features.html) · [Parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html) · [Advanced topics](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html)
- [Python API](https://lightgbm.readthedocs.io/en/stable/Python-API.html) · [Early stopping](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.early_stopping.html) · [Booster](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html)
- [Back to supervised learning](../README.md)
