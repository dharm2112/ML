# Build the hierarchy in NumPy

Run `python from-scratch/hierarchy.py` from the module root. Inspect [distances, linkage and cut](hierarchy.py) in that order. The four rows give an upper triangle of six distances, three merges and two groups at height four.

The implementation accepts Euclidean or Manhattan input for single, complete and average linkage. Ward and centroid require Euclidean geometry. Use small finite matrices. Check each update against [the merge trace](../theory/03_Internal_Working/README.md).
