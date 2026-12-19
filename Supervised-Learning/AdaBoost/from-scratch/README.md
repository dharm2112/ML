# NumPy AdaBoost

Run `python from-scratch/boost.py` from AdaBoost. Compare [the printed steps](boost.py) with [the hand calculation](../theory/10_Complete_Mathematical_Dry_Run/README.md). A rule tuple stores the feature index, threshold and vote sign on the right. Check that each weight vector sums to one.

The [tests](../production/tests/test_ada.py) cover perfect fits, chance performance and SAMME scaling.
