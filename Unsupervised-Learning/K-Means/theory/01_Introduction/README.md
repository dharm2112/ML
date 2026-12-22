# 1 · Introduction

**Goal** — Explain segmentation without labels.

Open [intuition](intuition.ipynb) in JupyterLab.

Suppose a mall knows each customer's annual income and spending score. A supervised model could predict a known outcome such as next month's purchase. An unsupervised model instead searches for structure in the measured features. No correct customer group is supplied.

A cluster is a set of rows assigned to the same representative. Its centroid is their coordinate-wise mean, which can describe a customer who does not exist. K is the requested number of representatives. A new customer joins the nearest one. The integer labels are arbitrary and may swap across fits.

With addresses [1,3,9,11], two depots at 2 and 10 serve nearby pairs. A single depot at 6 is farther away. Adding depots reduces travel error but costs more to operate. Choosing K requires a purpose.

K-Means is fast, simple and convenient for assigning new rows. Try it for compact numeric segments, color palettes or vector prototypes. Squared distance gives distant observations disproportionate influence. Overlapping, curved or very unequal-density groups can make the result misleading.

## Practice

Why would including a sequential customer ID produce meaningless groups?

[Module guide](../../README.md) · [Next lesson](../02_Mathematics/README.md)
