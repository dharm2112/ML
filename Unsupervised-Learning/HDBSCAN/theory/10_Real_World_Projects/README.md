# 10 Real World Projects

**Goal** — Investigate customers, transactions and GPS locations.

## 1. Customer segmentation

[Aggregate orders](../../production/segments.py) into days since last purchase on 1 January 2025, number of orders and total spend. The [customer output](../../outputs/customers.csv) has 240 people, four groups and 34 unassigned. Inspect the [baseline](../../outputs/baseline.json) before naming segments. One 12-person group has zero persistence. Check how often it survives a different minimum size.

Compare [Mall Customers](../../outputs/mall_profiles.csv). Two groups share median annual income of $78k but have median spending scores of 86 and 12. Income alone would hide that difference. These profiles describe a sample and do not establish future purchase behavior.

## 2. Transaction review

[Rank transactions](../../examples/projects.py) by GLOSH using amount, daily count and distance. With a review budget of 15, this run finds **0 of 11** simulated positives in 300 rows. Precision at 15 and recall are both zero. An unusual neighborhood and a fraud label answer different questions. Inspect missed cases and compare a labeled baseline before considering deployment.

## 3. Geographic hotspots

Convert latitude then longitude from degrees to radians. Haversine gives an angle. Multiply by roughly 6,371 for kilometers. Preserve geographic geometry instead of standardizing each axis. The generator supplies three populations of unequal spread. The project adds a distant observation. [Results](../../outputs/zones.csv) show three zones and two isolated points.

**Exercise.** Check whether both isolated points are far from the whole sample or only from a nearby dense core.

[Previous lesson](../09_Data_Preprocessing/README.md) · [Module guide](../../README.md) · [Next lesson](../11_Visualization/README.md)
