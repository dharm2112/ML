# 12 · Projects

**Goal** — Interpret three projects.

## 1. Mall Customer Segmentation

Run `python production/train.py`. The [report](../../outputs/mall.json) selects five clusters from annual income in thousands and spending score. These IDs refer to the saved run and can change with retraining.

| ID | Customers | Mean income (k$) | Score | Interpretation and next check |
|---|---:|---:|---:|---|
| 0 | 81 | 55.30 | 49.52 | Middle range. Use as a baseline cohort. |
| 1 | 39 | 86.54 | 82.13 | Higher income and spending. Test retention offers. |
| 2 | 22 | 25.73 | 79.36 | Lower income and high score. Check purchase frequency before inferring value. |
| 3 | 35 | 88.20 | 17.11 | Higher income and low score. Investigate product relevance. |
| 4 | 23 | 26.30 | 20.91 | Lower income and score. Check channel access and purchase history. |

Income and score alone cannot establish profitability or the effect of a promotion. Validate hypotheses with additional data and controlled tests.

## 2. E-commerce RFM

Run `python examples/projects.py`. Each row is one simulated order. At 1 January 2025 recency is days since the last order, frequency counts orders and monetary value sums spend. Apply log1p and standardize. Three groups are prescribed for this exercise. Interpret original units after fitting.

![RFM groups](../../outputs/visualizations/rfm.png)

The 76 recent frequent customers averaged 17.29 orders and 1,842.19 spend units. Test retention. The 91 least active customers averaged 145 days since purchase. Test reactivation against a control. The other 73 averaged 8.23 orders. Investigate repeat purchase opportunities. The generator deliberately creates different purchasing patterns.

## 3. Image compression

The same script reshapes a downsampled RGB photograph to 68,480 rows of three values. Learn 16 colors on 5,000 sampled pixels. Assign every pixel, round the centers and store palette indices. The [indexed PNG](../../outputs/visualizations/palette.png) is reopened to check exact reconstruction of the quantized pixels.

![Original RGB and reduced palette](../../outputs/visualizations/compression.png)

Four bits can encode 16 colors. A theoretical packed representation needs four bits per pixel plus 48 palette bytes. Actual PNG size includes filtering, metadata and lossless coding. The [report](../../outputs/projects.json) compares 205,440 raw RGB bytes with 16,010 indexed PNG bytes. This is not a comparison against the source JPEG. See [photograph credit](../../datasets/README.md).

## Practice

Double the palette size. How do error, required bits and file size change?

[Module guide](../../README.md) · [Previous lesson](../11_Visualization/README.md) · [Next lesson](../13_Production/README.md)
