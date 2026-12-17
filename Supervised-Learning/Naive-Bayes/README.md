# Naive Bayes

Find out why a spam filter might flag a dinner invitation. Follow the word “free” from a probability calculation to a misclassified message.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/Naive-Bayes
python -m pip install -r production/requirements.txt
python examples/probability.py
```

Run the remaining commands from `Supervised-Learning/Naive-Bayes`.

## Core idea

Start with the prior probability of spam. Multiply by the likelihood of the observed words in each class, then normalize the class scores. The model treats features as independent given the class.

For the first session, read lessons 1–3, work out the spam posterior by hand and compare it with the first line from [probability.py](examples/probability.py). The answer should be 0.75.

## Learning path

Start with [theory](theory/README.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

1. [Introduction](theory/01_Introduction/README.md)
2. [Probability Fundamentals](theory/02_Probability_Fundamentals/README.md)
3. [Bayes’ theorem](theory/03_Bayes_Theorem/README.md)
4. [Conditional Independence](theory/04_Conditional_Independence/README.md)
5. [Mathematical Foundation](theory/05_Mathematical_Foundation/README.md)
6. [Smoothing Techniques](theory/06_Smoothing_Techniques/README.md)
7. [Gaussian Naive Bayes](theory/07_Gaussian_Naive_Bayes/README.md)
8. [Multinomial Naive Bayes](theory/08_Multinomial_Naive_Bayes/README.md)
9. [Bernoulli Naive Bayes](theory/09_Bernoulli_Naive_Bayes/README.md)
10. [Categorical Naive Bayes](theory/10_Categorical_Naive_Bayes/README.md)
11. [Complement Naive Bayes](theory/11_Complement_Naive_Bayes/README.md)
12. [Naive Bayes Comparison](theory/12_Naive_Bayes_Comparison/README.md)
13. [Data Preprocessing](theory/13_Data_Preprocessing/README.md)
14. [From Scratch](theory/14_From_Scratch/README.md)
15. [scikit-learn](theory/15_Scikit_Learn/README.md)
16. [Model Evaluation](theory/16_Model_Evaluation/README.md)
17. [Advanced Concepts](theory/17_Advanced_Concepts/README.md)
18. [Production Projects Interviews](theory/18_Production_Projects_Interviews/README.md)

Each lesson ends with an assignment.

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/README.md) | Concepts, mathematical derivations and exercises |
| [from-scratch/](from-scratch/README.md) | NumPy implementation and worked calculations |
| [sklearn/](sklearn/README.md) | Library estimators and parameter examples |
| [examples/](examples/README.md) | Runnable experiments and projects |
| [datasets/](datasets/README.md) | Data sources, features and targets |
| [outputs/](outputs/README.md) | Saved results and figures |
| [production/](production/README.md) | Training, evaluation, inference and tests |

## Examples and visualizations

```bash
python from-scratch/naive_bayes.py
python sklearn/nb_demo.py
python examples/projects.py
python examples/advanced.py
python examples/plots.py
```

Observe how smoothing changes the probability of a rare word. Compare the [spam predictions](outputs/visualizations/spam.png) with the [saved error rows](outputs/expected_predictions.csv).

![Smoothing](outputs/visualizations/smoothing.png)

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

The production guide also shows how to start the local spam prediction API and send a test message.

## Interview preparation

Open [Interview traps](INTERVIEW_TRAPS.md) for five questions with worked answers and follow-ups. Try this one first.

> Can the predicted class stay correct while confidence becomes misleading?

Continue with the [90 interview questions and answers](theory/interview.md).

## References

- [scikit-learn user guide](https://scikit-learn.org/stable/modules/naive_bayes.html) and [estimator API](https://scikit-learn.org/stable/api/sklearn.naive_bayes.html)
- [Jurafsky and Martin, Naive Bayes and Text Classification](https://web.stanford.edu/~jurafsky/slp3/old_aug24/4.pdf)
- [Rennie et al., Tackling the Poor Assumptions of Naive Bayes Text Classifiers](https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf)

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
