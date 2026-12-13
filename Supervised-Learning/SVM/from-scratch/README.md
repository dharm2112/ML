# Linear soft-margin SVM in NumPy

Run `python from-scratch/linear_svm.py` followed by `python examples/geometry.py` from SVM. The first script solves a symmetric 2D example. The second generates noisy data, fits scaling statistics on training rows only and reports accuracy on 50 unseen rows.

Read [linear_svm.py](linear_svm.py) alongside the [objective derivation](../theory/worked_examples.md). Convert the two sorted classes to −1 and +1. Start with zero weights and intercept. Compute signed margins, accumulate the subgradient from points below one, add the weight penalty and step downhill. The rate decays as step raised to −0.75 to reduce oscillation near the hinge. Keep the evaluated iterate with lowest objective. At zero score the second class wins.

The full-batch cost for T epochs, n rows and d columns is O(Tnd). Dense storage includes O(nd) for data and temporary active rows plus O(T) loss history. Prediction costs O(d) per example. Large C or unscaled features may require smaller steps.

`margin_indices_` includes points at signed margin ≤1.001, including violations. The primal solver has no dual coefficients and its candidates can differ from exact support vectors. It handles binary dense finite inputs. Nonlinear kernels require a constrained dual optimizer or explicit feature mapping. See [the numerical tests](../production/tests/test_svm.py) for finite differences and a closed-form reference.
