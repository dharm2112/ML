# NumPy implementation

From CatBoost run `python from-scratch/ordered.py`. Read [ordered.py](ordered.py) alongside [lesson 4](../theory/04_From_Scratch/README.md). First check that the encoder updates each key only after emitting the current statistic. Then work out why leaf slot 1 is empty.

The teaching regressor uses finite numeric inputs, a single categorical field, one fixed ordering and squared loss. It implements ordered features with ordinary residual fitting. The native [comparison](../examples/advanced.py) also runs CatBoost's Ordered mode.
