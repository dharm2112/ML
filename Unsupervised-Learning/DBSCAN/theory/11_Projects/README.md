# 11 · Projects

**Goal** — Investigate three offline projects.

## 1. Geographic hotspots

Run `python examples/projects.py`. The script generates 138 simulated GPS observations, converts latitude and longitude to radians and divides 0.35 km by Earth’s approximate mean radius of 6,371.0088 km. Haversine distance with a Ball Tree and MinPts=5 gives three groups and four isolated rows.

![Offline coordinate map](../../outputs/visualizations/locations.png)

Rows 69, 135, 136 and 137 were isolated. The first came from a simulated dense region, showing that even a generated group member can lie on the fringe. The chart describes observation density and cannot establish actual population density.

## 2. Transaction anomalies

Fit log1p, median imputation and robust scaling on amount, daily transaction count and distance for 300 synthetic training rows. Use ε=0.75 and MinPts=6. The training partition has 18 noise points. For 100 held-out rows flag those farther than ε from every saved training core. Labels enter only during evaluation.

![Distance distribution on the holdout](../../outputs/visualizations/transactions.png)

| Actual | Unflagged | Flagged |
|---|---:|---:|
| Ordinary | 93 | 4 |
| Simulated fraud | 3 | 0 |

Precision, recall and F1 were zero. All four false alarms had zero daily transactions. The three labeled fraud cases had 4, 7 and 6. Investigate the count definition and compare alternatives on a separate validation set. A rare observation is a review candidate, not proof of fraud.

## 3. Mall behavior

Run `python production/train.py`. The [report](../../outputs/mall.json) contains 153 cores, 24 borders and 23 noise points among 200 customers.

| ID | Count | Mean income (k$) | Spending score | Interpretation |
|---|---:|---:|---:|---|
| 0 | 16 | 24.75 | 75.38 | Lower income, high score |
| 1 | 12 | 24.58 | 9.58 | Lower income, very low score |
| 2 | 7 | 22.43 | 34.43 | Small lower-income pocket |
| 3 | 88 | 55.23 | 48.58 | Broad middle group |
| 4 | 31 | 80.29 | 83.19 | Higher income, high score |
| 5 | 23 | 80.96 | 12.78 | Higher income, low score |

The five-center K-Means baseline assigns everyone. Its adjusted Rand agreement with DBSCAN on the 177 retained customers is 0.875. This measures agreement between two partitions. The [curved moons example](../../outputs/visualizations/moons.png) isolates the role of shape more clearly than these customer records.

## Practice

If only five transaction alerts can be reviewed each day, how would you evaluate a ranking by nearest-core distance?

[Module guide](../../README.md) · [Previous lesson](../10_Visualization/README.md) · [Next lesson](../12_Production/README.md)
