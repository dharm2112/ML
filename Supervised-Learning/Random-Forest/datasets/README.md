# Offline Datasets and Ten Projects

Every requested project has runnable code in `examples/practical_projects.py`. The business/student/agricultural datasets below are **synthetic teaching fixtures**, not measured customer outcomes or domain-approved policies. Housing reuses existing repository educational data.

| Project | Source | Train/test setup | Target |
| :--- | :--- | :--- | :--- |
| Iris | Bundled `load_iris` | 150 total rows; seeded stratified split | Three flower classes |
| Breast Cancer | Bundled `load_breast_cancer` | 569 total rows; seeded stratified split | 0 malignant, 1 benign |
| Loan approval | Copied synthetic Decision-Tree CSVs | 300 / 100 | `approved` (0/1) |
| Customer churn | Copied synthetic Decision-Tree CSVs | 300 / 100 | `churned` (0/1) |
| Credit risk | `generate_data.py` | 300 / 100 | `defaulted` (0/1) |
| Fraud | `generate_data.py` | 300 / 100 | `fraudulent` (0/1), deliberately rare |
| Housing | Copied repository educational housing data | 80 / 20 | `price` in lakhs |
| Student performance | `generate_data.py` | 300 / 100 | `score` from 0 to 100 |
| Sales | `generate_data.py` | 300 / 100 | `units`, continuous synthetic demand |
| Crop yield | `generate_data.py` | 300 / 100 | `yield_tonnes_ha` |

## Feature Schemas

Exact numeric/categorical lists and target names live in [config.py](../production/src/config.py). Files use `<name>_train.csv` and `<name>_test.csv`.

| Dataset | Numeric features | Nominal categorical features |
| :--- | :--- | :--- |
| Loan | income (arbitrary annual currency units), debt_ratio, credit_score | employment |
| Churn | tenure_months, monthly_charge (arbitrary currency units), support_calls | contract |
| Credit | income, debt_ratio, late_payments | employment |
| Fraud | amount (arbitrary currency), transactions_day, distance_km | channel |
| Housing | area (sq ft), bedrooms, age (years), bathrooms, location_score, decorative_index | None |
| Student | study_hours, attendance (percent), prior_score | study_mode |
| Sales | advertising (arbitrary spend), price, footfall | promotion |
| Crop | rainfall_mm, temperature_c, fertilizer (arbitrary input units) | soil |

Loan/churn provenance and generation formulas are in the existing [Decision Tree dataset guide](../../Decision-Tree/datasets/README.md) and its generator. Housing originates from the [Elastic Net educational dataset](../../Elastic-Net/datasets/README.md). Copies make this module runnable independently without importing another module's code or data at runtime.

## Reproducible Generation

Run `python datasets/generate_data.py` from Random-Forest to regenerate **credit, fraud, student, sales and crop** files only. It uses seed 42, visible formulas plus random noise, approximately 3% missing feature cells, and a 75%/25% split (stratified for classification). Labels are generated before missingness is introduced. Loan/churn retain their original approximately 4% missingness. Blank CSV cells are NaN; integer-like features can have floating dtypes because of missing values.

Sales rows are independent synthetic observations, not chronological observations. A real sales forecast needs time-aware validation and feature availability checks. The fraud test set is small with very few positives, so its recall/AUC estimates are particularly uncertain; the project demonstrates methodology rather than reliable operational detection rates.

Iris class order is setosa/versicolor/virginica. Inspect bundled loaders' `DESCR` and `target_names` for original source descriptions and label mappings. The medical benchmark is educational and is not a diagnostic system. No network downloads are needed after dependency installation.
