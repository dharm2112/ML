# Generated Results

`metrics.json` records the production Iris model's held-out metrics, selected parameters, training CV macro F1 and scikit-learn version. `expected_predictions.csv` contains the 38 test rows with actual and predicted labels. These results belong to the fixed split in `production/src/data_loader.py`; they are not universal KNN benchmarks.

Regenerate from `production` with `python -m src.train` followed by `python -m src.evaluate`. The complete trained model is stored locally as `knn_iris.joblib` and ignored by Git. Run `python -m src.predict` to load it and time a five-row prediction batch.

From the KNN directory, `python outputs/visualizations/generate_plots.py` regenerates:

- `visualizations/decision_boundaries.png`: K=1, 9 and 75 on noisy moons.
- `visualizations/choosing_k.png`: five-fold validation error and fold standard deviation.
- `visualizations/regression.png`: uniform versus inverse-distance local averaging.

The plots use seeded synthetic data for intuition. The boundary panels are fitted-data illustrations, not held-out evaluation. Runtime timings are printed rather than committed because they depend on the machine and load.
