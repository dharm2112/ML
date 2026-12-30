# HDBSCAN

[Unsupervised learning](../README.md) · [Previous model — OPTICS](../OPTICS/README.md) · [Interview traps](INTERVIEW_TRAPS.md)

**Step 5 of the clustering path.** Can a crowded shopping street and a spread-out market both count as clusters? Start with [intuition](theory/01_Introduction/README.md), follow the graph through the [seven-point example](theory/03_Mathematics/README.md), then run the code.

## Quick start

From the repository root in PowerShell with Python 3.12, create a dedicated environment. The standalone hdbscan package supplies tree plots, soft memberships and approximate prediction.

```powershell
cd Unsupervised-Learning/HDBSCAN
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python from-scratch/density.py
python sklearn/library.py
```

Expect two triples and one noise point in the hand example. Run `python -m jupyterlab` here to open the eight notebooks using the environment kernel.

## Core idea

1. **Core distance** measures the radius needed to reach nearby observations.
2. **Mutual reachability** makes links through sparse areas more expensive.
3. **Minimum spanning tree** preserves the connections needed at every distance cut.
4. **Condensed tree** tracks viable groups as weak links disappear. EOM compares their stability to decide which branches to keep.

## Learning path

| Step | Lesson | Goal |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Decide when one density threshold is too restrictive |
| 2 | [Internal Working](theory/02_Internal_Working/README.md) | Trace a sparse bridge through the MST and tree |
| 3 | [Mathematics](theory/03_Mathematics/README.md) | Reproduce all seven labels by hand |
| 4 | [From Scratch](theory/04_From_Scratch/README.md) | Build and check each step in NumPy |
| 5 | [Library Implementation](theory/05_Library_Implementation/README.md) | Read model attributes and export membership vectors |
| 6 | [Hyperparameter Tuning](theory/06_Hyperparameter_Tuning/README.md) | Tune size and density separately |
| 7 | [Evaluation Metrics](theory/07_Evaluation_Metrics/README.md) | Compare agreement, geometry and coverage |
| 8 | [Advanced Concepts](theory/08_Advanced_Concepts/README.md) | Distinguish outliers, soft membership and prediction |
| 9 | [Data Preprocessing](theory/09_Data_Preprocessing/README.md) | Choose features, transforms and a metric |
| 10 | [Real World Projects](theory/10_Real_World_Projects/README.md) | Investigate customers, transactions and GPS locations |
| 11 | [Visualization](theory/11_Visualization/README.md) | Read four views of the same hierarchy |
| 12 | [Production ML](theory/12_Production_ML/README.md) | Train, serve and monitor a frozen pipeline |
| 13 | [Algorithm Comparison](theory/13_Algorithm_Comparison/README.md) | Choose among five clustering algorithms |
| 14 | [Interview Questions](theory/14_Interview_Questions/README.md) | Practice 50 questions with answers |

## Module structure

| Folder | Start here |
|---|---|
| [theory](theory/README.md) | Lessons and notebooks |
| [from-scratch](from-scratch/README.md) | Inspect the NumPy algorithm |
| [sklearn](sklearn/README.md) | Combine hdbscan with scikit-learn |
| [examples](examples/README.md) | Apply three project workflows |
| [datasets](datasets/README.md) | Check origins, units and simulated data |
| [production](production/README.md) | Train, query, monitor and test |
| [outputs](outputs/README.md) | Inspect saved runs and plots |

## Examples and visualizations

```powershell
python sklearn/experiments.py
python sklearn/preprocessing.py
python examples/projects.py
python examples/mall.py
```

![Five algorithms on the same 500 points](outputs/visualizations/comparison.png)

Gray crosses show noise. Compare [all five algorithms](outputs/comparison.csv) and inspect [24 parameter settings](outputs/tuning.csv). Check the rejected fraction before comparing silhouettes. The [tree plots](theory/11_Visualization/README.md) explain where the splits occur.

## Production and testing

```powershell
python production/train.py
python production/monitor.py
python -m pytest production/tests -q
python -m uvicorn api:app --app-dir production
```

Use the [runbook](production/README.md) for request examples and limitations. The local demo serves existing segments. New groups require refitting.

## Interview preparation

Practice the [50 questions](theory/14_Interview_Questions/README.md) and [five interview traps](INTERVIEW_TRAPS.md). Explain why a stable branch can still disappear after a refit.

## References

- [How HDBSCAN works](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html)
- [Parameter selection](https://hdbscan.readthedocs.io/en/latest/parameter_selection.html)
- [Soft clustering](https://hdbscan.readthedocs.io/en/latest/soft_clustering.html)
- [Predicting new points](https://hdbscan.readthedocs.io/en/latest/prediction_tutorial.html)
- [scikit-learn HDBSCAN and neighbor conventions](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html)

Next model — [Gaussian Mixture Models](../GMM/README.md). Compare density membership strengths with posterior component probabilities.
