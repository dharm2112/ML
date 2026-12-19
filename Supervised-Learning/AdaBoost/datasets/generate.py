"""Rebuild the simulated classroom data with a fixed seed."""
from pathlib import Path

import numpy as np

rng = np.random.default_rng(42)
income = rng.integers(1500, 9501, 600)
debt = rng.integers(0, 4001, 600)
history = rng.integers(0, 16, 600)
score = 2 - 6 * debt / income + .15 * (history - 5)
approved = rng.random(600) < 1 / (1 + np.exp(-score))
np.savetxt(Path(__file__).with_name("loans.csv"),
           np.column_stack([income, debt, history, approved]), fmt="%d", delimiter=",",
           header="income,debt,history_years,approved", comments="")
