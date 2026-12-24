# DBSCAN · Density-Based Spatial Clustering of Applications with Noise

Start with eight points on a road. Watch two groups form, explain why the last point stays outside them and apply the same idea to GPS locations, transactions and mall customers.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in PowerShell. Start at the repository root and skip environment creation if you already have one.

```powershell
Set-Location Unsupervised-Learning/DBSCAN
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r production/requirements.txt
python from-scratch/density.py
```

Expect final labels **[0, 0, 0, 0, 1, 1, 1, −1]**. The last observation is noise. Keep DBSCAN as your working directory. If activation is unavailable, use `.\.venv\Scripts\python.exe` in place of `python`.

## Core idea

At positions [0,1,2,3,7,8,9,13], draw a radius of 1 around each point. Count the point itself. With MinPts=3, positions 1, 2 and 8 are core. They expand their groups to nearby border points. Position 13 has no nearby core.

![Step-by-step cluster expansion](outputs/visualizations/expansion.gif)

Point 0 starts as tentative noise and becomes a border member when point 1 expands. Use [the manual calculation](theory/02_Mathematical_Foundation/README.md) to check every row. A [static final frame](outputs/visualizations/roles.png) is also available.

## Learning path

After [K-Means](../K-Means/README.md) and [Hierarchical Clustering](../Hierarchical-Clustering/README.md), work through the first four lessons before using scikit-learn. Launch `python -m jupyterlab` for the [eight notebooks](theory/README.md).

| # | Lesson | What you will practice |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Recognize a cluster without choosing K |
| 2 | [Mathematical Foundation](theory/02_Mathematical_Foundation/README.md) | Calculate neighborhoods and reachability |
| 3 | [Internal Working](theory/03_Internal_Working/README.md) | Trace the expansion queue |
| 4 | [From Scratch](theory/04_From_Scratch/README.md) | Implement DBSCAN from scratch |
| 5 | [Scikit Learn](theory/05_Scikit_Learn/README.md) | Use the scikit-learn interface |
| 6 | [Hyperparameter Tuning](theory/06_Hyperparameter_Tuning/README.md) | Choose ε and MinPts together |
| 7 | [Evaluation Metrics](theory/07_Evaluation_Metrics/README.md) | Evaluate clusters and noise separately |
| 8 | [Advanced Concepts](theory/08_Advanced_Concepts/README.md) | Diagnose ambiguous borders and scaling limits |
| 9 | [Preprocessing](theory/09_Preprocessing/README.md) | Choose a representation before measuring density |
| 10 | [Visualization](theory/10_Visualization/README.md) | Read the expansion and sensitivity charts |
| 11 | [Projects](theory/11_Projects/README.md) | Investigate three offline projects |
| 12 | [Production](theory/12_Production/README.md) | Serve new rows without pretending to refit |
| 13 | [Comparison](theory/13_Comparison/README.md) | Compare six clustering methods on curved groups |
| 14 | [Interview Questions](theory/14_Interview_Questions/README.md) | Practice 50 interview questions |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/README.md) | 14 lessons, eight notebooks and 50 interview questions |
| [from-scratch/](from-scratch/README.md) | NumPy neighborhood search and queue-based expansion |
| [sklearn/](sklearn/README.md) | 40 parameter settings, preprocessing and algorithm comparisons |
| [examples/](examples/README.md) | Projects, animation, plots and inference profiling |
| [datasets/](datasets/README.md) | Customer data, synthetic transactions and GPS observations |
| [outputs/](outputs/README.md) | Saved assignments, evaluation results and visualizations |
| [production/](production/README.md) | Training, frozen-core assignment, FastAPI and tests |

## Examples and visualizations

```powershell
python sklearn/experiments.py
python examples/plots.py
python examples/projects.py
python production/train.py
python examples/profile.py
```

![Two curved groups under DBSCAN and K-Means](outputs/visualizations/moons.png)

DBSCAN followed both arcs in this seeded example. K-Means scored higher on silhouette. [Lesson 7](theory/07_Evaluation_Metrics/README.md) explains the disagreement. Compare the [k-distance graph](outputs/visualizations/selection.png) with the [three project results](theory/11_Projects/README.md), including the failed fraud screen.

## Production and testing

```powershell
python production/train.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

DBSCAN has no conventional predict method. The [local API](production/README.md) matches incoming rows to the nearest saved core within ε. It cannot discover new clusters until retraining. Stop the server with Ctrl+C.

## Interview preparation

Start with [five interview traps](INTERVIEW_TRAPS.md), then try [50 questions with answers](theory/14_Interview_Questions/README.md). Explain why a shared border cannot join two dense groups.

## References

- [Ester, Kriegel, Sander and Xu, A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise, KDD 1996](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf)
- [Scikit-learn DBSCAN API](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html) · [Clustering guide](https://scikit-learn.org/stable/modules/clustering.html)
- [Unsupervised learning order](../README.md) · [Data sources](datasets/README.md)
