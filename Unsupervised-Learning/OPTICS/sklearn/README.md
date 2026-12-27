# Scikit-learn experiments

Run `python sklearn/experiments.py` from OPTICS. The [script](experiments.py) compares NumPy with scikit-learn on two inputs, checks six fitted density graphs at nine Xi settings each and compares algorithms on reproducible synthetic data.

Open [the report](../outputs/experiments.json). Internal scores exclude noise and include coverage. External partition measures treat −1 as a category. The preprocessing section holds the estimator settings fixed to isolate representation changes.
