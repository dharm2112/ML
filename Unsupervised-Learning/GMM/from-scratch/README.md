# NumPy EM

From the [module root](../README.md) run `python from-scratch/em.py`, then `python from-scratch/visualize.py`.

The eight [implementation stages](../theory/04_From_Scratch/README.md) share functions in [em.py](em.py) and a separate [plot script](visualize.py). Use [the tests](../production/tests/test_em.py) to check scalar and multivariate densities, both updates, convergence and singular inputs.

Pass a two-dimensional feature matrix even for one feature. Use positive regularization for ordinary datasets. The hand calculation uses zero regularization only to reproduce the arithmetic exactly.
