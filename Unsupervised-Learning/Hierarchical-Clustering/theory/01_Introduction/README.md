# 1 · Introduction

**Goal** — Explain nested groups without formulas.

Open the notebook [first merge](first_merge.ipynb).

Imagine four customers A, B, C and D with spending values 0, 2, 7 and 10. Which pair looks closest? A and B differ by only two. C and D form another close pair. At a broader level, all four belong to one group.

A hierarchy keeps these different levels together. A dendrogram draws the leaves at the bottom and joins them at the height where groups merge. A horizontal cut turns the tree into a partition.

![Four customers and each step](../../outputs/visualizations/walkthrough.png)

**Agglomerative clustering** starts with one group per customer and repeatedly merges two groups. **Divisive clustering** starts with everyone together and repeatedly splits a group. They can give different trees because the decisions happen in different orders.

Use a hierarchy to explore product families, organize short documents or compare sample profiles. A full tree lets you revisit many cluster counts. K-Means directly fits one chosen K and can assign new records to its fitted centers. Hierarchical merges are irreversible, sensitive to scale and often expensive on large datasets.

## Practice

Draw the same four customers as one group, two groups and four groups. Which of the two-group decisions survive at the next level?

[Module guide](../../README.md) · [Next lesson](../02_Mathematical_Foundation/README.md)
