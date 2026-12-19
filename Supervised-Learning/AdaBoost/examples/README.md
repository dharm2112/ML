# Experiments

From the [module root](../README.md#quick-start), run `python examples/curves.py` to recreate the [weight and accuracy plots](../outputs/README.md). [curves.py](curves.py) reserves the loan holdout before measuring staged validation accuracy and three-fold learning curves.

For [benchmark.py](benchmark.py), install `python -m pip install -r production/benchmark.txt`, then run `python examples/benchmark.py`. Compare all six AUC scores on the same rows. Repeat fit timings before drawing conclusions about speed.
