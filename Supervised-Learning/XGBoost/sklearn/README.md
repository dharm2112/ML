# Scikit-learn and native XGBoost

Read [lesson 21](../theory/21_Scikit_Learn_API/README.md) for the estimator interface and [lesson 22](../theory/22_Native_API/README.md) for the native Booster. Run [apis.py](apis.py) from the XGBoost directory.

```bash
python sklearn/apis.py
```

The experiment uses the same diabetes split for both APIs. It checks the predictions at the selected iteration, saves a temporary checkpoint, reloads it and trains three more rounds. The Iris section compares native multiclass probabilities with one-vs-rest predictions.

For preprocessing and cross-validation, see the [churn pipeline](../production/src/preprocessing.py) and [project examples](../examples/projects.py).
