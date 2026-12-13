# Results and figures

[Project results](projects.json) compare four classifiers on the same split and four regression workflows. The linear-kernel winner from the housing search had MAE 1.60 lakhs on twenty examples, compared with 4.19 for the RBF-only search. The SVM comparison includes tuning time while the baselines use fixed settings.

[Calibrated metrics](metrics.json) and [predictions](expected_predictions.csv) come from the separate production workflow. Its matrix has 89 true negatives, one false positive, one false negative and 52 true positives on the seeded test partition. Class 1 means malignant. The two workflows can give different labels because the production model averages calibrated folds.

Train the production model first, then run `python outputs/visualizations/generate_plots.py` from SVM. Explore [margins](visualizations/margin.png), [losses](visualizations/losses.png), [radial mapping](visualizations/mapping.png), [kernels](visualizations/kernels.png), [C and gamma](visualizations/c_gamma.png), [Iris](visualizations/iris.png), [the epsilon tube](visualizations/svr.png) and [held-out ROC and precision–recall curves](visualizations/evaluation.png). The first seven figures illustrate fitted geometry. Only the evaluation figure uses the production holdout.
