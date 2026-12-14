# Data sources and limitations

| Source | Shape or labels | Purpose |
|---|---|---|
| [spam.csv](spam.csv) | 36 ham, 12 spam | Teaching corpus with imbalanced labels |
| [sentiment.csv](sentiment.csv) | 20 positive, 20 negative | Short reviews with overlapping templates |
| scikit-learn load_iris | 150 flowers, 4 features | Multiclass Gaussian fit |
| scikit-learn load_digits | 357 images of 3 or 8, 64 pixels | Common benchmark for five variants |
| scikit-learn load_breast_cancer | 569 rows, 30 measurements | Wisconsin Diagnostic classification and calibration |

Both CSVs are original hand-written examples with columns `label,text`. Small samples and repeated wording make their scores unreliable estimates of performance on real messages. In particular, splitting paired review templates can put almost identical sentences with opposite labels on opposite sides of the split.

The main projects reserve 25% with stratification and seed 42. The streaming demo uses every spam row and reports only fitted counts and an illustration. The numeric datasets ship with scikit-learn. Read each loader’s `DESCR` for provenance. Wisconsin label 0 is malignant and maps to the positive class in the project. Do not use this exercise for clinical decisions.
