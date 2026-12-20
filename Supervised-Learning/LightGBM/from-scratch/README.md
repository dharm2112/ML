# Histogram regression in NumPy

Run `python from-scratch/histogram.py` from LightGBM. In [the code](histogram.py) trace fit → encode → grow → candidate → apply. The trace records node ID, feature index, bin index and gain for every accepted split.

Try l2=0 and compare the first split with [lesson 7](../theory/07_Leaf_Weight_And_Split_Gain/README.md). The educational loop supports dense finite numeric matrices and squared loss. It stores training cuts and scans candidate bins in Python. Use [the native example](../production/churn.py) for real LightGBM trees.
