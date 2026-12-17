# Support Vector Machines (SVM)

Find the separating margin between two classes, then explore nonlinear kernels and support vector regression.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/SVM
python -m pip install -r production/requirements.txt
python examples/geometry.py
```

Run the remaining commands from `Supervised-Learning/SVM`.

## Core idea

A support vector machine chooses a separating surface by balancing margin width against violations. Start with the points at −1 and +1, derive the separating line, then train the same idea on flowers, diagnostic measurements and house prices.

![NumPy margin candidates and SVC support vectors](outputs/visualizations/margin.png)

The dashed lines mark scores −1 and +1. The black rings show which points constrain the fit or lie near its margins. Compare the two panels before reading [the derivation](theory/worked_examples.md).

For a linear model, divide a decision score by the norm of its weight vector to obtain signed distance in the scaled feature space.

## Learning path

Start with [theory](theory/concepts.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

Each lesson ends with homework. The links pair each topic with code, calculations or figures. The seven repository folders group lessons by purpose.

| Lesson | Practice |
|---|---|
| [1. Introduction](theory/concepts.md#1-introduction) | [margin.png](outputs/visualizations/margin.png) |
| [2. Hyperplanes](theory/concepts.md#2-hyperplanes) | [geometry.py](examples/geometry.py) |
| [3. Support vectors and margins](theory/concepts.md#3-support-vectors-and-margins) | [worked_examples.md](theory/worked_examples.md) |
| [4. Hard margin](theory/concepts.md#4-hard-margin) | [worked_examples.md](theory/worked_examples.md) |
| [5. Soft margin](theory/concepts.md#5-soft-margin) | [c_gamma.png](outputs/visualizations/c_gamma.png) |
| [6. Loss functions](theory/concepts.md#6-loss-functions) | [losses.png](outputs/visualizations/losses.png) |
| [7. Optimization](theory/concepts.md#7-optimization) | [worked_examples.md](theory/worked_examples.md#dual-and-kkt) |
| [8. Kernel trick](theory/concepts.md#8-kernel-trick) | [mapping.png](outputs/visualizations/mapping.png) |
| [9. Kernel families](theory/concepts.md#9-kernel-families) | [kernels.png](outputs/visualizations/kernels.png) |
| [10. C and gamma](theory/concepts.md#10-c-and-gamma) | [projects.py](examples/projects.py) |
| [11. Classification](theory/concepts.md#11-classification) | [svm_demo.py](sklearn/svm_demo.py) |
| [12. Support vector regression](theory/concepts.md#12-support-vector-regression) | [svr.png](outputs/visualizations/svr.png) |
| [13. Preprocessing](theory/concepts.md#13-preprocessing) | [advanced.py](examples/advanced.py) |
| [14. NumPy implementation](theory/concepts.md#14-numpy-implementation) | [README.md](from-scratch/README.md) |
| [15. Scikit-learn](theory/concepts.md#15-scikit-learn) | [README.md](sklearn/README.md) |
| [16. Evaluation](theory/concepts.md#16-evaluation) | [evaluation.png](outputs/visualizations/evaluation.png) |
| [17. Advanced methods](theory/concepts.md#17-advanced-methods) | [advanced.py](examples/advanced.py) |
| [18. Troubleshooting](theory/concepts.md#18-troubleshooting) | [test_svm.py](production/tests/test_svm.py) |
| [19. Projects](theory/concepts.md#19-projects) | [README.md](datasets/README.md) |
| [20. Production](theory/concepts.md#20-production) | [README.md](production/README.md) |
| [21. Interview preparation](theory/concepts.md#21-interview-preparation) | [interview_questions.md](theory/interview_questions.md) |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/) | Concepts, mathematical derivations and exercises |
| [from-scratch/](from-scratch/) | NumPy implementation and worked calculations |
| [sklearn/](sklearn/) | Library estimators and parameter examples |
| [examples/](examples/) | Runnable experiments and projects |
| [datasets/](datasets/) | Data sources, features and targets |
| [outputs/](outputs/) | Saved results and figures |
| [production/](production/) | Training, evaluation, inference and tests |

## Examples and visualizations

```bash
python from-scratch/linear_svm.py
python sklearn/svm_demo.py
python examples/projects.py
python examples/advanced.py
```

![Effect of C and gamma](outputs/visualizations/c_gamma.png)

Read across to vary the kernel radius and down to change the cost of violations. Use cross-validation to select parameters.

See the [output guide](outputs/README.md) for saved results and figures.

## Production and testing

Follow the [production guide](production/README.md) for configuration and input requirements. Train the model before evaluation and prediction.

```bash
cd production
python -m src.train
python -m src.evaluate
python -m src.predict
python -m pytest -q
cd ..
```

The [three projects](datasets/README.md) use local or bundled data, including the Elastic Net housing CSVs. Generate the evaluation chart after training the model.

```bash
python outputs/visualizations/generate_plots.py
```

The [production example](production/README.md) covers calibration, monitoring and local inference.

## Interview preparation

Open [Interview traps](INTERVIEW_TRAPS.md) for five questions with worked answers and follow-ups. Try this one first.

> Is a decision score of 2 a distance of two units?

Continue with the [module interview questions](theory/interview_questions.md).

## References

The [scikit-learn SVM guide](https://scikit-learn.org/stable/modules/svm.html) covers mathematical formulations and multiclass behavior. Consult the [SVC reference](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html), [SVR reference](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html) and [SVM examples](https://scikit-learn.org/stable/auto_examples/svm/index.html) alongside the local exercises. The saved run used scikit-learn 1.4.2.

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
