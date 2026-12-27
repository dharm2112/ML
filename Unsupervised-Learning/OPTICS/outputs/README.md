# Saved results

| Results | Rebuild from OPTICS |
|---|---|
| [Reference checks, 54 settings, comparisons and scaling](experiments.json) | `python sklearn/experiments.py` |
| [GPS and transaction report](projects.json), [location chart](visualizations/gps.png) and [transaction plot](visualizations/transactions.png) | `python examples/projects.py` |
| [Mall profiles, ordering and intervals](mall.json) | `python production/train.py` |
| [Hand trace](visualizations/walkthrough.png), [valleys](visualizations/ordering.png), [3D core distances](visualizations/surface.png), [Xi](visualizations/xi.png), [mall groups](visualizations/mall.png) and [comparison](visualizations/comparison.png) | `python examples/plots.py` after training |
| [Performance and stability](profile.json) | `python examples/profile.py` after training |

Measurements used Python 3.12 and scikit-learn 1.4.2. The profile replays the first 1, 50 or 100 customer rows as additional records. Each latency estimate covers ten warm calls without HTTP transport. RSS includes Python and imported libraries. Timing and cluster numbers can vary.
