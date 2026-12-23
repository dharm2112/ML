# 11 · Visualization

**Goal** — Read customer and document trees alongside the data.

![Mall customer tree and original features](../../outputs/visualizations/mall.png)

The left chart shows all 200 leaves. The dashed line lies between the merges that produce five and four groups. The right chart returns to annual income and spending score in the original units. The colors in a dendrogram are display choices. Use branch membership rather than color names to connect separate figures.

Four circles mark the rows assigned differently by the nearest-centroid shortcut. The historical Ward partition minimizes the increase in scatter at each merge. It does not repeatedly reassign every row to its closest final center.

![Documents clustered by cosine distance](../../outputs/visualizations/documents.png)

Document labels show the known topics only after fitting. The distance axis uses average cosine dissimilarity. A height of 1 here does not carry the same meaning as height 1 on the Ward chart.

Run `python examples/plots.py` after training and `python examples/projects.py` for the text and heatmap figures.

## Practice

Use the [five-linkage chart](../../outputs/visualizations/linkages.png) to identify the method that joins the two pairs earliest.

[Module guide](../../README.md) · [Previous lesson](../10_Advanced_Concepts/README.md) · [Next lesson](../12_Projects/README.md)
