# 8 · Dendrogram

**Goal** — Read a dendrogram and choose a cut.

Open the notebook [height slider](height_slider.ipynb).

![Follow the branches from the four labeled leaves](../../outputs/visualizations/walkthrough.png)

Start at a leaf and move **up**. The first horizontal connector joins it to another branch. Read that connector against the height axis. The horizontal gap between leaf names has no distance meaning. Swapping the left and right children of a node preserves the hierarchy.

| Cut height | Merges below the line | Groups |
|---:|---|---|
| 1 | None | A, B, C, D |
| 2.5 | AB | AB, C, D |
| 4 | AB and CD | AB, CD |
| 8 | All | ABCD |

Count the vertical branches crossing a horizontal line. From 3 to 7.5 there is a gap of 4.5 with no merge. Any cut strictly inside this interval gives two groups. A long vertical span suggests a partition that survives many threshold choices. An isolated outlier can also create a large jump.

Avoid equality when comparing libraries. For this monotone example SciPy fcluster with the distance criterion includes a merge at the cut. Scikit-learn’s distance_threshold excludes merges at or above it. At exactly 3 these conventions produce two and three groups respectively. The [teaching code](../../from-scratch/hierarchy.py) includes equality and refuses height cuts on inversions.

## Practice

Draw a line at 6. Then rotate the two leaves under AB. What changes about membership?

[Module guide](../../README.md) · [Previous lesson](../07_Hyperparameter_Tuning/README.md) · [Next lesson](../09_Evaluation_Metrics/README.md)
