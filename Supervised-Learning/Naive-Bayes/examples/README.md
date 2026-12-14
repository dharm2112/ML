# Practical assignments

Run these scripts from this directory after [setup](../README.md).

| Command | Checkpoint |
|---|---|
| `python probability.py` | Verify spam and cricket posteriors, duplicated evidence and underflow |
| `python projects.py` | Fit all five models on digits, then evaluate spam, reviews and Wisconsin data |
| `python advanced.py` | Observe weighted class counts as the corpus arrives in batches |
| `python plots.py` | Rebuild all five figures without a display |

For each project, pick one error in [projects.json](../outputs/projects.json). Use its zero-based row in the corresponding test split, identify the positive class from `classes[1]` and explain why the score fell on the wrong side of 0.5. Compare validation results before proposing changes. Reserve fresh data for evaluating any changes motivated by test errors.
