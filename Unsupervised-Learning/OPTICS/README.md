# OPTICS · Ordering Points To Identify the Clustering Structure

Follow seven observations through a priority queue. Then use the same ordering to explore dense and sparse groups at different scales.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Start at the repository root in PowerShell with Python 3.12. Skip environment creation if you already have one.

```powershell
Set-Location Unsupervised-Learning/OPTICS
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r production/requirements.txt
python from-scratch/ordering.py
```

Expect processing order **[0, 2, 3, 1, 4, 5, 6]** in the first column and labels **[0, 1, 0, 0, 1, 1, −1]** at radius 5. Keep OPTICS as your working directory. If activation is unavailable, use `.\.venv\Scripts\python.exe` in place of `python`.

## Core idea

Imagine points at 0, 10, 1, 3, 12, 15 and 30. Start at 0 and require three neighbors including the point itself. The third nearest point is 3 units away. That is the **core distance**. Point 0 offers a reachability of 3 to both 1 and 3. Visiting 1 improves the offer to 3 from three units to two.

![Seven points in input and processing order](outputs/visualizations/walkthrough.png)

The diamonds show local core distance. The bars show the best route offered by an earlier point. An infinity symbol means the point started a new expansion. See the [numerical trace](theory/03_Internal_Working/README.md) to follow each step.

## Learning path

Review [DBSCAN](../DBSCAN/README.md) first. Follow lessons 1–4 before running the library implementation. Launch `python -m jupyterlab` to open the [eight notebooks](theory/README.md).

| # | Lesson | What you will practice |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Recognize structure at different densities |
| 2 | [Mathematical Foundation](theory/02_Mathematical_Foundation/README.md) | Calculate core and reachability distances |
| 3 | [Internal Working](theory/03_Internal_Working/README.md) | Trace the seed list and processing order |
| 4 | [From Scratch](theory/04_From_Scratch/README.md) | Build the ordering and extract clusters in NumPy |
| 5 | [Scikit Learn](theory/05_Scikit_Learn/README.md) | Inspect fitted arrays and the scikit-learn interface |
| 6 | [Hyperparameter Tuning](theory/06_Hyperparameter_Tuning/README.md) | Separate ordering parameters from extraction parameters |
| 7 | [Evaluation Metrics](theory/07_Evaluation_Metrics/README.md) | Evaluate a partition without hiding noise |
| 8 | [Advanced Concepts](theory/08_Advanced_Concepts/README.md) | Read steep areas and nested Xi intervals |
| 9 | [Preprocessing](theory/09_Preprocessing/README.md) | Choose distance units before fitting |
| 10 | [Visualization](theory/10_Visualization/README.md) | Interpret the reachability plot from left to right |
| 11 | [Projects](theory/11_Projects/README.md) | Run and critique three offline projects |
| 12 | [Production](theory/12_Production/README.md) | Refit bounded batches and monitor stability |
| 13 | [Comparison](theory/13_Comparison/README.md) | Compare algorithms and two extraction methods |
| 14 | [Interview Questions](theory/14_Interview_Questions/README.md) | Practice 50 interview questions |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/README.md) | 14 lessons, eight notebooks and 50 interview questions |
| [from-scratch/](from-scratch/README.md) | NumPy neighborhood search, priority queue and fixed cuts |
| [sklearn/](sklearn/README.md) | 54 parameter settings, Xi and algorithm comparisons |
| [examples/](examples/README.md) | Project scripts, plots and profiling |
| [datasets/](datasets/README.md) | Mall data, synthetic transactions and simulated GPS coordinates |
| [outputs/](outputs/README.md) | Reports, reachability plots and comparisons |
| [production/](production/README.md) | Training, versioned artifacts, batch clustering and FastAPI tests |

## Examples and visualizations

```powershell
python sklearn/experiments.py
python examples/projects.py
python production/train.py
python examples/plots.py
python examples/profile.py
```

![Spatial ordering and reachability valleys](outputs/visualizations/ordering.png)

The [customer extraction](outputs/visualizations/xi.png) shows how labels change when Xi changes. Compare [three projects](theory/11_Projects/README.md) and [five clustering families](theory/13_Comparison/README.md). Check the unassigned fraction before interpreting any silhouette score.

## Production and testing

```powershell
python production/train.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

The [local API](production/README.md) refits a combined batch and measures changes to the original labels. Cluster IDs are request-specific. Stop the server with Ctrl+C.

## Interview preparation

Start with [five interview traps](INTERVIEW_TRAPS.md), then try the [50 answered questions](theory/14_Interview_Questions/README.md). Explain how a point can have finite core distance and infinite reachability.

## References

- [Ankerst et al., OPTICS, Ordering Points To Identify the Clustering Structure](https://doi.org/10.1145/304182.304187)
- [Scikit-learn OPTICS](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.OPTICS.html) · [Reachability plot example](https://scikit-learn.org/stable/auto_examples/cluster/plot_optics.html)
- [Xi extraction](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.cluster_optics_xi.html) · [DBSCAN-style extraction](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.cluster_optics_dbscan.html)
- [Unsupervised learning order](../README.md) · [Data sources](datasets/README.md)
