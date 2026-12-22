# K-Means Clustering

Group 200 mall customers by income and spending, implement Lloyd’s algorithm in NumPy and explore why different methods recommend different numbers of clusters.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Start at the repository root in PowerShell with Python 3.12. Skip creation if you already have a virtual environment.

```powershell
Set-Location Unsupervised-Learning/K-Means
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r production/requirements.txt
python from-scratch/lloyd.py
```

Expect inertia near 165.398 after three updates. Keep K-Means as your working directory. If activation is unavailable, substitute `.\.venv\Scripts\python.exe` for `python`. Run `python -m jupyterlab` to explore the [eight notebooks](theory/README.md).

## Core idea

Put two depots at addresses 1 and 9 to serve [1,3,9,11]. Assign each address to its nearer depot. Move each depot to the mean of its group. At 2 and 10 the squared travel cost drops from 8 to 4. Repeat until assignments stabilize.

![Initial centers and each update](outputs/visualizations/iterations.png)

Read [the mathematical derivation](theory/02_Mathematics/README.md), then [trace the algorithm](theory/03_Internal_Working/README.md). The crosses show centers. Color shows current membership.

## Learning path

| # | Lesson | What you will practice |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Explain segmentation without labels |
| 2 | [Mathematics](theory/02_Mathematics/README.md) | Derive the objective and centroid update |
| 3 | [Internal Working](theory/03_Internal_Working/README.md) | Trace Lloyd’s algorithm and stopping rules |
| 4 | [From Scratch](theory/04_From_Scratch/README.md) | Implement K-Means with NumPy |
| 5 | [Scikit Learn](theory/05_Scikit_Learn/README.md) | Inspect the scikit-learn estimator |
| 6 | [Hyperparameter Tuning](theory/06_Hyperparameter_Tuning/README.md) | Experiment with initialization and convergence |
| 7 | [Optimal K Selection](theory/07_Optimal_K_Selection/README.md) | Choose K using multiple signals |
| 8 | [Evaluation Metrics](theory/08_Evaluation_Metrics/README.md) | Separate internal quality from external agreement |
| 9 | [Preprocessing](theory/09_Preprocessing/README.md) | Choose a meaningful representation |
| 10 | [Advanced Concepts](theory/10_Advanced_Concepts/README.md) | Adapt K-Means to scale and geometry |
| 11 | [Visualization](theory/11_Visualization/README.md) | Read boundaries, silhouettes and projections |
| 12 | [Projects](theory/12_Projects/README.md) | Interpret three projects |
| 13 | [Production](theory/13_Production/README.md) | Train, serve and monitor a versioned pipeline |
| 14 | [Comparisons](theory/14_Comparisons/README.md) | Compare clustering families |
| 15 | [Interview Questions](theory/15_Interview_Questions/README.md) | Practice 50 interview questions |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/README.md) | 15 lessons, eight notebooks and interview practice |
| [from-scratch/](from-scratch/README.md) | NumPy seeding, assignment, empty-cluster repair and convergence |
| [sklearn/](sklearn/README.md) | Tuning, evaluation and clustering comparisons |
| [examples/](examples/README.md) | RFM, image compression, figures and inference profiling |
| [datasets/](datasets/README.md) | Customer data, source credits and schemas |
| [outputs/](outputs/README.md) | Reports, visualizations and the indexed image |
| [production/](production/README.md) | Training, inference, drift monitoring, FastAPI and tests |

## Examples and visualizations

```powershell
python sklearn/experiments.py
python production/train.py
python examples/plots.py
python examples/projects.py
python examples/profile.py
```

![Three ways to choose K](outputs/visualizations/selection.png)

The mall project selects five groups by silhouette. The first qualifying gap statistic suggests one. [Lesson 7](theory/07_Optimal_K_Selection/README.md) explains the disagreement. Inspect the [customer profiles, simulated RFM segments and palette comparison](theory/12_Projects/README.md).

## Production and testing

```powershell
python production/train.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

Training creates a local joblib artifact. Follow the [service guide](production/README.md) for example requests and monitoring. Stop the server with Ctrl+C.

## Interview preparation

Try [50 answered questions](theory/15_Interview_Questions/README.md) and the [five interview traps](INTERVIEW_TRAPS.md). Explain why low inertia alone cannot establish the number of meaningful groups.

## References

- [Lloyd, Least Squares Quantization in PCM](https://doi.org/10.1109/TIT.1982.1056489)
- [Arthur and Vassilvitskii, k-means++](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)
- [Tibshirani, Walther and Hastie, Estimating the number of clusters via the gap statistic](https://doi.org/10.1111/1467-9868.00293)
- [scikit-learn clustering guide](https://scikit-learn.org/stable/modules/clustering.html) · [KMeans API](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- [Unsupervised learning guide](../README.md) · [Data credits](datasets/README.md)
