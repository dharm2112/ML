# Offline Learning Datasets

| Dataset | Source | Use |
| :--- | :--- | :--- |
| Iris | `sklearn.datasets.load_iris`, bundled with sklearn | 150 rows, 4 numeric measurements, 3 flower classes; stratified train/test split |
| Breast Cancer Wisconsin Diagnostic | `sklearn.datasets.load_breast_cancer`, bundled with sklearn | 569 rows, 30 numeric features, 2 classes; educational classification only |
| Housing | Copies of the existing [Elastic Net training/test data](../../Elastic-Net/datasets/README.md) | 80 training rows, 20 test rows; educational house-price regression |
| Moons and sine curve | Seeded generators in plot script | Illustrative boundaries, CV error and regression curves |

Housing files are `housing_train.csv` and `housing_test.csv`. Features: `area` (square feet), `bedrooms`, `age` (years), `bathrooms`, `location_score` (1–10), `decorative_index` (irrelevant feature). Target: `price` in lakhs. They are small educational data, not a verified market sample. The supplied split is retained; the test CSV never participates in tuning.

Iris production feature names are `sepal_length`, `sepal_width`, `petal_length`, `petal_width` (centimeters). Targets 0, 1, 2 mean setosa, versicolor, virginica. Breast Cancer targets 0 and 1 mean malignant and benign respectively; inspect the loader's `target_names` in code. No network download is required. Full source descriptions for bundled data are available through each loader's `DESCR` field.
