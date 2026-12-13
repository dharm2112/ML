# Project data

| Project | Inputs and target | Evaluation |
|---|---|---|
| Iris | Bundled load_iris, 150 flowers, four sepal/petal measurements in cm, setosa/versicolor/virginica | Seeded stratified 112/38 split. The figure uses petal length and width alone. |
| Breast Cancer Wisconsin Diagnostic | Bundled load_breast_cancer, 569 rows and 30 numeric measurements | Seeded stratified 426/143 split. In this module class **1 means malignant**, reversing the loader's original coding. |
| House prices | Existing [housing dataset](../../Elastic-Net/datasets/README.md), six features and price in lakhs | Keep 80 training and 20 test rows separate. Tune with four training folds. |

The housing script reads the original CSVs by repository-relative path. Its predictors are area, bedrooms, age, bathrooms, location_score and decorative_index. Copying only the SVM directory omits that dependency. Both bundled loaders expose source information in DESCR. The diagnostic example is an educational benchmark with no clinical validation.

Run [the Iris tour](../sklearn/svm_demo.py) and [the other projects](../examples/projects.py). Compare linear and RBF boundaries, confusion matrices and AUC, then inspect how C and tube width change housing errors.
