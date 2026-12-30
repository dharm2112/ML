# Gaussian Mixture Models (GMM)

[Unsupervised learning](../README.md) · [Previous model — HDBSCAN](../HDBSCAN/README.md) · [Interview traps](INTERVIEW_TRAPS.md)

**Step 6 of the unsupervised path.** Can a customer be a 99% match for one segment and still look unusual? Learn to answer with two numbers — posterior probability and log density.

## Quick start

Read the [four-point calculation](theory/03_Mathematics/README.md) first. From the repository root in PowerShell with Python 3.12 run the following commands.

```powershell
cd Unsupervised-Learning/GMM
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python from-scratch/em.py
python from-scratch/visualize.py
python sklearn/library.py
```

Look for centers near −1.5 and 1.5 in the line example. Start `python -m jupyterlab` from this folder to experiment with the eight notebooks in lessons 1–8.

## Core idea

A Gaussian describes a center and spread. A mixture adds a weight for each Gaussian. **Expectation-Maximization** alternates between estimating how much each component explains each observation and updating the components using those shares.

![EM from density curves to fitted ellipses](outputs/visualizations/em.png)

## Learning path

| Step | Lesson | Goal |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Explain what a posterior probability means |
| 2 | [Internal Working](theory/02_Internal_Working/README.md) | Follow one observation through EM |
| 3 | [Mathematics](theory/03_Mathematics/README.md) | Derive both updates and reproduce the four-point fit |
| 4 | [From Scratch](theory/04_From_Scratch/README.md) | Check NumPy EM against reference results |
| 5 | [Library Implementation](theory/05_Library_Implementation/README.md) | Inspect the fitted object and generate new rows |
| 6 | [Covariance Types](theory/06_Covariance_Types/README.md) | Connect covariance constraints to decision boundaries |
| 7 | [Hyperparameter Tuning](theory/07_Hyperparameter_Tuning/README.md) | Compare initialization, restarts and regularization |
| 8 | [Model Selection](theory/08_Model_Selection/README.md) | Count free parameters and select a model |
| 9 | [Advanced Concepts](theory/09_Advanced_Concepts/README.md) | Compare Bayesian mixtures and likelihood-based alerts |
| 10 | [Data Preprocessing](theory/10_Data_Preprocessing/README.md) | Prepare meaningful features without leakage |
| 11 | [Real World Projects](theory/11_Real_World_Projects/README.md) | Segment customers, flag transactions and group images |
| 12 | [Visualization](theory/12_Visualization/README.md) | Interpret contours, weights, convergence and PCA |
| 13 | [Production ML](theory/13_Production_ML/README.md) | Train, serve and monitor a saved pipeline |
| 14 | [Algorithm Comparison](theory/14_Algorithm_Comparison/README.md) | Choose a clustering method for a concrete problem |
| 15 | [Interview Questions](theory/15_Interview_Questions/README.md) | Rehearse 50 questions with worked answers |

## Module structure

| Folder | What to open |
|---|---|
| [theory](theory/README.md) | 15 lessons with a hand calculation and eight notebooks |
| [from-scratch](from-scratch/README.md) | NumPy EM and ellipse plots |
| [sklearn](sklearn/README.md) | Library methods, 28 candidate models and 12 initialization runs |
| [examples](examples/README.md) | Customer, transaction and image projects |
| [datasets](datasets/README.md) | Offline data sources and feature definitions |
| [production](production/README.md) | Saved pipeline, monitoring, API and tests |
| [outputs](outputs/README.md) | Reproducible results and plots |

## Examples and visualizations

```powershell
python sklearn/selection.py
python examples/projects.py
```

Compare [decision boundaries](outputs/visualizations/boundaries.png) and [selection criteria](outputs/visualizations/criteria.png). On the seeded 600-point example both AIC and BIC favor three full-covariance components. In the [applied projects](theory/11_Real_World_Projects/README.md), examine uncertain customers, check false alerts and inspect handwritten digits.

## Production and testing

```powershell
python production/train.py
python production/monitor.py
python -m pytest production/tests -q
python -m uvicorn api:app --app-dir production
```

The [local runbook](production/README.md) includes a sample request, monitoring checks and deployment limitations.

## Interview preparation

Use the [50 answered questions](theory/15_Interview_Questions/README.md) and [five interview traps](INTERVIEW_TRAPS.md). Practice deriving the responsibility formula and counting free covariance parameters without code.

## References

- [Scikit-learn mixture model guide](https://scikit-learn.org/stable/modules/mixture.html)
- [GaussianMixture API](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html)
- [BayesianGaussianMixture API](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.BayesianGaussianMixture.html)
- [Dempster, Laird and Rubin on EM](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)

Next planned topics — Mean Shift, Spectral Clustering and BIRCH.
