# House Price Prediction Dataset

This dataset is designed to demonstrate **Regularization** (Ridge, Lasso, and Elastic Net) on a realistic multi-feature regression problem with correlated features and an irrelevant noisy feature.

## Files

| File | Rows | Description |
| :--- | :---: | :--- |
| `train.csv` | 80 | Training split with features and `price` target |
| `test.csv` | 20 | Held-out test split for final evaluation |
| `sample_input.csv` | 5 | Unlabeled feature rows for inference testing |

## Schema

| Column | Type | Description |
| :--- | :--- | :--- |
| `area` | int | House size in sq ft (correlated with `bedrooms` and `bathrooms`) |
| `bedrooms` | int | Number of bedrooms |
| `age` | int | Age of the house in years |
| `bathrooms` | int | Number of bathrooms |
| `location_score` | float | Neighborhood quality score (1–10) |
| `decorative_index` | float | Irrelevant/noisy feature (tests shrinkage & feature selection) |
| `price` | float | Target house price in lakhs (present in `train.csv` and `test.csv`) |
