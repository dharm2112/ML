# Scikit-learn Logistic Regression

Industry-standard Logistic Regression workflows using `scikit-learn`.

## Covered Workflows

1. **Simple 1D Binary Classification**: `fit()`, `predict()`, `predict_proba()`, and `score()`.
2. **Leak-Free Production Pipeline**: `StandardScaler` + `LogisticRegression` on `load_breast_cancer()`.
3. **Hyperparameter Tuning (`GridSearchCV`)**: Tuning `C` and L1/L2 `penalty` on `datasets/train.csv`.
4. **Multiclass (Softmax) Classification**: 3-class probability prediction on `load_iris()`.

## Run

```bash
python sklearn/logistic_regression.py
```
