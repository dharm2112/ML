# Dataset Documentation

## Dataset Name

Study Hours vs Exam Scores

## Description

A small synthetic dataset created to demonstrate Simple Linear Regression.
It represents a hypothetical relationship between the number of hours a student studies and their exam score, following the exact linear relationship:

$$\text{exam\_score} = 20 + 10 \times \text{study\_hours}$$

## Features

| Column | Data Type | Description |
| :--- | :--- | :--- |
| `study_hours` | Float | Number of hours spent studying |
| `exam_score` | Float | Exam score (target variable) |

## Dataset Details

- **Input feature**: `study_hours`
- **Target variable**: `exam_score`
- **Training rows**: 7 (`train.csv`)
- **Testing rows**: 2 (`test.csv`)
- **Prediction sample rows**: 3 (`sample_input.csv`)
- **Missing values**: None
- **Duplicate records**: None
- **Data source**: Synthetic dataset generated for educational purposes in this repository.
- **License**: MIT repository license applies to this original sample data.

## Files

- `train.csv`: Training examples (`study_hours` from 1 to 7).
- `test.csv`: Testing examples (`study_hours` 8 and 9).
- `sample_input.csv`: New unlabeled examples for prediction (`2.5`, `5.5`, `8`).

## Important Note

This dataset is intentionally simple and noiseless to help learners verify mathematical calculations, gradient descent convergence, and evaluation metrics by hand. It should not be treated as real student-performance data or used to draw real-world conclusions.
