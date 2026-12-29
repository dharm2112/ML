# Three applied projects

From the [module root](../README.md), run `python examples/projects.py` to train customer segments, rank unusual transactions and locate geographic groups. Then run `python examples/mall.py` for a second segmentation exercise on the shared Mall Customers data.

![Customer segments, ranked transactions and zones](../outputs/visualizations/projects.png)

[Project walkthrough](../theory/10_Real_World_Projects/README.md) · [Main script](projects.py) · [Mall comparison](mall.py)

Read the gray crosses as unassigned observations. The middle panel uses a continuous local outlier score. Check [the review results](../outputs/projects.json) before using those scores to prioritize investigations.
