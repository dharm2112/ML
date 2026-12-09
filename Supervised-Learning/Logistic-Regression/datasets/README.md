# Student Pass Prediction Datasets

This folder contains the synthetic classification datasets used across the **Logistic Regression** module (`sklearn/`, `production/`, and `examples/`).

## Files

| File | Rows | Description |
| :--- | :---: | :--- |
| `train.csv` | 240 | Stratified training split with 5 features + binary `passed` target |
| `test.csv` | 60 | Stratified holdout test split for evaluation |
| `sample_input.csv` | 5 | Feature-only inference examples (no `passed` column) |

## Feature Schema

| Column | Type | Range / Units | Description |
| :--- | :--- | :--- | :--- |
| `study_hours` | `float` | `0.5 – 10.0` hrs/day | Average daily study hours |
| `assignments_completed` | `int` | `0 – 10` | Number of completed assignments |
| `attendance_rate` | `float` | `45.0 – 100.0` (%) | Class attendance percentage |
| `practice_score` | `float` | `25.0 – 98.0` | Mock/practice test score |
| `sleep_hours` | `float` | `4.5 – 9.0` hrs/night | Average nightly sleep duration |
| `passed` *(target)* | `int` | `0` (Fail) or `1` (Pass) | Binary classification label |
