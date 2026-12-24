# Saved results

| Result | Rebuild from DBSCAN |
|---|---|
| [Assignments and customer profiles](mall.json) | `python production/train.py` |
| [Moons, sensitivity, scaling and border order](experiments.json) | `python sklearn/experiments.py` |
| [GPS and anomaly results](projects.json), [coordinate map](visualizations/locations.png) and [transaction distances](visualizations/transactions.png) | `python examples/projects.py` |
| [Animation](visualizations/expansion.gif), [last frame](visualizations/roles.png), [moons](visualizations/moons.png), [customer groups](visualizations/mall.png), [k-distance](visualizations/selection.png) and [3D projection](visualizations/projection.png) | `python examples/plots.py` |
| [Latency, memory and drift](profile.json) | `python examples/profile.py` after training |

Snapshots use Python 3.12 and scikit-learn 1.4.2. Timings cover 30 warm calls per batch size and exclude HTTP transport. Resident memory includes Python and libraries. Cluster numbers can change across fits.
