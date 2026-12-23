# Hierarchical Clustering

Start with four customers. Build a tree one merge at a time, learn to read its branches and use it to explore customer segments, documents and synthetic gene expression profiles.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 from the repository root in PowerShell. Skip environment creation if you already have one.

```powershell
Set-Location Unsupervised-Learning/Hierarchical-Clustering
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r production/requirements.txt
python from-scratch/hierarchy.py
```

Look for merge heights **2, 3 and 7.5** and labels **[0, 0, 1, 1]**. The first two customers belong together and so do the last two. Keep this folder as your working directory. If activation is unavailable, use `.\.venv\Scripts\python.exe` in place of `python`.

## Core idea

A, B, C and D spend 0, 2, 7 and 10 units. First join A with B. Next join C with D. The average distance between the two pairs is (7+10+5+8)/4 = 7.5.

![The four customers at every step](outputs/visualizations/walkthrough.png)

Read the left chart from the bottom up. At height 4 the dashed line crosses two branches. Move it down to 2.5 and you get three groups. Try this in the [cut-height notebook](theory/08_Dendrogram/height_slider.ipynb).

## Learning path

New to clustering? Review [K-Means](../K-Means/README.md), then follow the lessons in order. For a short first session, work through lessons 1–4 and try the cut in lesson 8.

| # | Lesson | What you will practice |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Explain nested groups without formulas |
| 2 | [Mathematical Foundation](theory/02_Mathematical_Foundation/README.md) | Measure pairwise separation |
| 3 | [Internal Working](theory/03_Internal_Working/README.md) | Update the matrix after every merge |
| 4 | [Linkage Methods](theory/04_Linkage_Methods/README.md) | Calculate all five linkage methods |
| 5 | [From Scratch](theory/05_From_Scratch/README.md) | Build a tree with NumPy |
| 6 | [Scikit Learn](theory/06_Scikit_Learn/README.md) | Use SciPy and scikit-learn correctly |
| 7 | [Hyperparameter Tuning](theory/07_Hyperparameter_Tuning/README.md) | Tune linkage, metric, count and connectivity |
| 8 | [Dendrogram](theory/08_Dendrogram/README.md) | Read a dendrogram and choose a cut |
| 9 | [Evaluation Metrics](theory/09_Evaluation_Metrics/README.md) | Evaluate the tree and its flat partitions |
| 10 | [Advanced Concepts](theory/10_Advanced_Concepts/README.md) | Reason about scale, outliers and divisive trees |
| 11 | [Visualization](theory/11_Visualization/README.md) | Read customer and document trees alongside the data |
| 12 | [Projects](theory/12_Projects/README.md) | Complete three offline projects |
| 13 | [Production](theory/13_Production/README.md) | Separate historical labels from new-row assignment |
| 14 | [Comparison](theory/14_Comparison/README.md) | Select a clustering family for a new problem |
| 15 | [Interview Questions](theory/15_Interview_Questions/README.md) | Practice 40 interview questions |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/README.md) | 15 lessons, eight notebooks and 40 interview questions |
| [from-scratch/](from-scratch/README.md) | NumPy distances, five linkage methods and tree cuts |
| [sklearn/](sklearn/README.md) | SciPy and scikit-learn comparisons, selection and metrics |
| [examples/](examples/README.md) | Trees, heatmaps, projects and profiling |
| [datasets/](datasets/README.md) | Mall customers and two teaching datasets |
| [outputs/](outputs/README.md) | Saved metrics and visualizations |
| [production/](production/README.md) | Training, prototype assignment, FastAPI and tests |

## Examples and visualizations

```powershell
python sklearn/experiments.py
python production/train.py
python examples/plots.py
python examples/projects.py
python examples/profile.py
```

![Five linkage rules on the same values](outputs/visualizations/linkages.png)

Compare [the five calculations](theory/04_Linkage_Methods/README.md). Then inspect the [customer tree](outputs/visualizations/mall.png), [TF-IDF groups](outputs/visualizations/documents.png) and [synthetic expression heatmap](outputs/visualizations/expression.png). Run `python -m jupyterlab` for the [eight notebooks](theory/README.md).

## Production and testing

```powershell
python production/train.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

The original tree assigns the training customers. The [local API](production/README.md) uses a separate nearest-centroid rule for new records. It reproduced 196 of 200 historical assignments. Stop the server with Ctrl+C.

## Interview preparation

Try the [40 questions](theory/15_Interview_Questions/README.md) and [five interview traps](INTERVIEW_TRAPS.md). Start by explaining why a Ward height of 6 corresponds to an increase in squared error of 18.

## References

- [SciPy linkage definitions and complexity](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)
- [SciPy cut_tree](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.cut_tree.html) · [Dendrograms](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.dendrogram.html)
- [Scikit-learn AgglomerativeClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html)
- [Unsupervised learning guide](../README.md) · [Data sources](datasets/README.md)
