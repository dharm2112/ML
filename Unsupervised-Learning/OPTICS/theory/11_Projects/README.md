# 11 · Projects

**Goal** — Run and critique three offline projects.

## 1. GPS hotspots

Run `python examples/projects.py`. The generator creates two tight groups near each other and a wider third group. All contain 60 simulated locations. The code converts coordinates to radians and uses haversine distance. A 150 m radius becomes 0.15/6371.0088 radians.

![GPS comparison](../../outputs/visualizations/gps.png)

| Fit | Groups | Noise | Assigned from the sparse group |
|---|---:|---:|---:|
| OPTICS Xi, minimum size 30 | 3 | 0 | 60 |
| DBSCAN, 150 m | 2 | 62 | 0 |
| DBSCAN, 600 m | 2 | 18 | 42 |

Both DBSCAN runs yield two groups, yet their memberships differ sharply. The wider radius joins the nearby dense regions. These coordinates are simulated and do not measure population density.

## 2. Transaction investigation

The same script transforms amount, transactions per day and distance using log1p, median imputation and robust scaling. Fraud labels stay outside the fit. Row 0 starts the ordering and has infinite reachability. Exclude roots before finding the 95th percentile of finite values.

![Transaction reachability](../../outputs/visualizations/transactions.png)

The threshold 0.965 flagged 16 rows. The five largest finite values belonged to zero-based rows 109, 110, 243, 81 and 277. All 16 flags were Xi noise, but none matched the 11 simulated fraud labels. Treating all 224 noise rows as alerts caught the 11 positives alongside 213 false alarms. Neither rule is suitable as a fraud decision. This is an in-sample diagnostic, not a held-out performance estimate.

## 3. Customer segmentation

Run `python production/train.py`. It fits standardized annual income and spending score on 200 customers. The [saved report](../../outputs/mall.json) gives these profiles in original units.

| Group | Count | Mean income (k$) | Mean score |
|---|---:|---:|---:|
| 0 | 28 | 62.29 | 46.61 |
| 1 | 24 | 83.21 | 12.71 |
| 2 | 35 | 82.26 | 82.17 |
| Unassigned | 113 | 48.60 | 49.15 |

Groups 1 and 2 have similar incomes but very different scores. Check repeat purchases before designing any campaign. Unassigned customers do not constitute a fourth coherent segment.

## Practice

If outreach must cover 90% of customers, would this Xi configuration meet the requirement?

[Module guide](../../README.md) · [Previous lesson](../10_Visualization/README.md) · [Next lesson](../12_Production/README.md)
