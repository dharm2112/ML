# 10 · Advanced Concepts

**Goal** — Adapt K-Means to scale and geometry.

## K-Means++ seeding

Draw one observation uniformly. Let Dᵢ² be the squared distance to its nearest selected center. Draw the next row with probability Dᵢ²/ΣDⱼ² and repeat. For [0,2,6] starting at 0 the weights are [0,4,36], so 6 gets probability 0.9. This encourages spread without guaranteeing the global minimum. [NumPy seed](../../from-scratch/lloyd.py) uses one draw per step. Scikit-learn can evaluate several candidates greedily.

## Variants

- **Weighted** minimizes Σwᵢ‖xᵢ−μ‖². Differentiate to obtain Σwᵢxᵢ/Σwᵢ. The weighted mean of [0,10] with weights [3,1] is 2.5.
- **Mini-batch** uses small samples and running counts. For count n, move the center by (x−μ)/(n+1). Use partial_fit for streams and monitor stale centers.
- **Bisecting** starts at one group and repeatedly divides a chosen cluster into two.
- **Kernel** uses inner products in an implicit space. For cluster C, squared distance is κ(x,x)−2Σᵢκ(x,xᵢ)/|C|+Σᵢⱼκ(xᵢ,xⱼ)/|C|². An explicit Gram matrix takes quadratic memory.
- **K-Medoids** uses observed representatives and can use general dissimilarities. A Gaussian mixture gives soft membership probabilities instead of one hard assignment.

## Engineering costs

With n rows, d features, K centers, T updates and R starts, dense Lloyd work is roughly O(RTnKd). Data and centers need O(nd+Kd). The teaching broadcast also needs O(nKd) temporary space. Use blocks or the identity ‖x−μ‖²=‖x‖²+‖μ‖²−2xᵀμ to avoid a three-dimensional temporary.

Parallelize row assignments or independent starts. Distributed workers send per-cluster sums and counts for reduction. Divide global sums by global counts. Equal averaging of worker means fails when partition sizes differ. Limit nested BLAS and worker threads to prevent oversubscription.

## Practice

Two workers report means 1 and 9 with counts 99 and 1. Compute the global center.

[Module guide](../../README.md) · [Previous lesson](../09_Preprocessing/README.md) · [Next lesson](../11_Visualization/README.md)
