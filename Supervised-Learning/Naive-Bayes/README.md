# Naive Bayes

Why would a spam filter block a dinner invitation? Start with the probability of seeing “free” in each class. Then trace the word through a fitted model and explain a real error from the exercise.

## Start here

Run these commands from `Supervised-Learning/Naive-Bayes` with Python 3.12. The examples use local files and bundled datasets.

```powershell
python -m pip install -r production/requirements.txt
python examples/probability.py
python from-scratch/naive_bayes.py
python sklearn/nb_demo.py
python examples/projects.py
python examples/advanced.py
python examples/plots.py
```

For the first session, read lessons 1–3, work out the spam posterior by hand and compare it with the first line from [probability.py](examples/probability.py). The answer should be 0.75.

## Learning path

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

Each lesson ends with an assignment. Finish with [90 interview questions and answers](theory/interview.md).

## Practice

| Folder | What to do |
|---|---|
| [Theory](theory/README.md) | Derive the score and work through numerical examples |
| [From scratch](from-scratch/README.md) | Implement Gaussian, Multinomial and Bernoulli with NumPy |
| [scikit-learn](sklearn/README.md) | Inspect all five variants and handle unseen categories |
| [Datasets](datasets/README.md) | Check provenance, class balance and split rules |
| [Examples](examples/README.md) | Run three projects and a streaming experiment |
| [Production](production/README.md) | Tune, save, serve and test the spam pipeline |
| [Outputs](outputs/README.md) | Review metrics, error rows and five figures |

![Smoothing effect for rare words](outputs/visualizations/smoothing.png)

## Further reading

- [scikit-learn user guide](https://scikit-learn.org/stable/modules/naive_bayes.html) and [estimator API](https://scikit-learn.org/stable/api/sklearn.naive_bayes.html)
- [Jurafsky and Martin, Naive Bayes and Text Classification](https://web.stanford.edu/~jurafsky/slp3/old_aug24/4.pdf)
- [Rennie et al., Tackling the Poor Assumptions of Naive Bayes Text Classifiers](https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf)

Next study boosting fundamentals, Gradient Boosting, AdaBoost, XGBoost, LightGBM and CatBoost. Then move to K-Means, hierarchical clustering, DBSCAN and PCA.

[Back to the repository](../../README.md)
