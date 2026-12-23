# 12 · Projects

**Goal** — Complete three offline projects.

## Customer segmentation

Run `python production/train.py`. Exclude ID, age and gender. Standardize annual income and spending score before Ward clustering. The [report](../../outputs/mall.json) describes the selected groups in original units.

| ID | Customers | Mean income (k$) | Mean score | Question for follow-up |
|---|---:|---:|---:|---|
| 0 | 32 | 89.41 | 15.59 | Are offers relevant to this group? |
| 1 | 39 | 86.54 | 82.13 | Do repeat purchases explain the high score? |
| 2 | 85 | 55.81 | 49.13 | How varied is this central segment? |
| 3 | 21 | 25.10 | 80.05 | Do frequent small purchases drive the score? |
| 4 | 23 | 26.30 | 20.91 | Does the observation window miss occasional shoppers? |

These are exploratory questions. Cluster membership alone cannot establish the effect of a marketing action.

## Document clustering

Run `python examples/projects.py`. Twelve short documents use TF-IDF to downweight common terms. Average linkage with cosine distance groups related documents by orientation of their vectors. Inspect the [top terms](../../outputs/projects.json). Bread and yeast indicate baking, guitar and chords suggest music, and train and tickets identify travel. Topic labels are excluded from the feature matrix.

## Synthetic gene expression clustering

![Artificial samples and feature heatmap](../../outputs/visualizations/expression.png)

The same script creates 18 artificial samples with 12 anonymous expression-like columns. It standardizes the columns, builds a Ward tree over rows and orders heatmap rows by the leaves. The pattern column is held out. Both small exercises achieved ARI and NMI of 1 because the patterns are deliberately easy to separate. These are learning checks without biological or clinical conclusions.

## Practice

Replace some topic-specific words with vocabulary shared across topics. Which branches move first?

[Module guide](../../README.md) · [Previous lesson](../11_Visualization/README.md) · [Next lesson](../13_Production/README.md)
