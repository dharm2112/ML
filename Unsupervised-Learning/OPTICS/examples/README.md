# Experiments

Run from [OPTICS](../README.md#quick-start).

| Command | What it creates |
|---|---|
| `python examples/projects.py` | [Simulated coordinates, GPS comparison and transaction diagnostics](projects.py) |
| `python production/train.py` | [Reference bundle and customer report](../production/train.py) |
| `python examples/plots.py` | [Ordering, core distances, 3D view, Xi intervals and algorithm comparison](plots.py) after training |
| `python examples/profile.py` | [Runtime, memory and reference stability](profile.py) after training |

The GPS generator replaces locations.csv with deterministic teaching data. Store other coordinates separately.
