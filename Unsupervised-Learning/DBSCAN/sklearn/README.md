# Scikit-learn experiments

Run `python sklearn/experiments.py` from DBSCAN. The [script](experiments.py) compares six estimators on identical two-moon data, verifies a sparse precomputed graph, sweeps 40 customer settings and reverses the shared-border example.

Read the [saved results](../outputs/experiments.json). For internal metrics the script excludes noise and records coverage. External partition scores include noise as a separate category. An undefined internal metric is stored as null.
