# Experiments

Run from the [module root](../README.md#quick-start).

| Command | Result |
|---|---|
| `python examples/plots.py` | [Expansion animation, customer sensitivity, moons and projected coordinates](plots.py) |
| `python examples/projects.py` | [Regenerate simulated locations and evaluate held-out transactions](projects.py) |
| `python production/train.py` | [Fit the customer partition and save the reference cores](../production/train.py) |
| `python examples/profile.py` | [Measure inference time, resident memory and distribution shifts](profile.py) after training |

The location generator overwrites locations.csv with seed 42. Store other data separately.
