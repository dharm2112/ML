# Dataset Provenance and Schemas

All examples run offline after dependencies are installed. No personal customer, borrower or patient records were collected for this module.

| Dataset | Source | Split/use |
| :--- | :--- | :--- |
| Iris | `sklearn.datasets.load_iris`, bundled data | 150 rows, 4 numeric features, 3 flower classes; seeded stratified split |
| Breast Cancer Wisconsin Diagnostic | `sklearn.datasets.load_breast_cancer`, bundled data | 569 rows, 30 numeric features, 2 classes; educational benchmark |
| Loan approval | `generate_data.py`, synthetic formulas plus noise | 300 train / 100 test rows; mixed-data end-to-end pipeline |
| Customer churn | `generate_data.py`, synthetic formulas plus noise | 300 train / 100 test rows; mixed-data classification |
| Housing | Copies of [Elastic Net educational CSVs](../../Elastic-Net/datasets/README.md) | 80 training / 20 test rows, regression |
| Moons/sine | Seeded generators in the plot script | Boundary, complexity and regression illustrations |

## Synthetic Loan Data

Files: `loan_train.csv`, `loan_test.csv`.

| Column | Type | Meaning in this demonstration |
| :--- | :--- | :--- |
| `income` | numeric | Annual income in arbitrary currency units, generated between 20,000 and 120,000 |
| `debt_ratio` | numeric | Synthetic debt ratio between 0 and 0.8 |
| `credit_score` | numeric | Synthetic score between 450 and 850 |
| `employment` | categorical string | `salaried`, `self_employed`, `contract` |
| `approved` | integer target | 0 or 1 from a noisy synthetic formula; not real lending outcomes or approval policy |

## Synthetic Churn Data

Files: `churn_train.csv`, `churn_test.csv`.

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `tenure_months` | numeric | Generated tenure, 1–72 months |
| `monthly_charge` | numeric | Charge in arbitrary currency units, 20–130 |
| `support_calls` | numeric | Generated count from a Poisson distribution |
| `contract` | categorical string | `monthly`, `annual`, `two_year` |
| `churned` | integer target | 0 or 1 from a noisy synthetic formula |

The generator uses NumPy seed 42 and a stratified train/test split with seed 42. Approximately 4% of each feature's cells are independently made missing **after** target generation. The formulas are visible in `generate_data.py`; these are teaching fixtures, not representative population data. Some integer-valued features are stored as floats because CSV missingness needs a representation. Blank CSV cells are read as NaN. Regenerate with `python datasets/generate_data.py` from the module directory.

## Housing Data

Files: `housing_train.csv`, `housing_test.csv`. Features: `area` (square feet), `bedrooms`, `age` (years), `bathrooms`, `location_score` (1–10), `decorative_index` (irrelevant feature). Target: `price` in lakhs. This is existing small educational repository data, not a verified market sample. Its predefined test split stays out of tuning.

## Bundled Label Mappings

Iris classes 0/1/2 are setosa/versicolor/virginica. Breast Cancer classes 0/1 are malignant/benign; do not assume positive class 1 means malignant. Read each loader's `DESCR` for its source description and `target_names` for labels. The medical benchmark demonstrates ML mechanics and is not a validated diagnostic tool.
