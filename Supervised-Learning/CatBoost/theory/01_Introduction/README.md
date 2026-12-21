# 1 · Introduction

**Goal** — Explain why category handling affects generalization.

Imagine predicting placement from a student's age, city and education.

| Age | City | Education | Placed |
|---:|---|---|---|
| 21 | Ahmedabad | B.Tech | Yes |
| 22 | Surat | BCA | No |
| 20 | Vadodara | B.Tech | Yes |

A numeric split at city code 1.5 groups cities according to an arbitrary numbering. One-hot columns avoid that order, but thousands of cities make a wide table. Replacing each city with its placement rate sounds attractive. Here each city appears once, so its training rate reveals its own answer. A new student has no such advantage.

CatBoost stands for categorical boosting. Yandex developed it to handle problems like this in gradient-boosted trees. Mark columns as categorical. The library can test equality for small vocabularies or construct statistics using preceding rows in a permutation. It can also build combinations such as city and education.

There is a second problem. A model that trained on a row can have an unusually small error on it. Later trees learning from these errors see a different distribution from unseen data. Ordered boosting addresses this **prediction shift** by using prefix models. The two ordering techniques are related but distinct.

Use CatBoost as a candidate for churn, transaction screening, prices and search relevance. Compare simpler baselines on tiny data. Ordered training can cost extra time and memory, and no encoder can rescue features recorded after the outcome.

## Check the calculation

```python
cities = ["Ahmedabad", "Surat", "Vadodara"]
y = [1, 0, 1]
print(dict(zip(cities, y)))
```

Each full-data city average equals its only label. A random train/test split performed after computing those averages would leak held-out labels.

[Explore the implementation](../../from-scratch/ordered.py)

## Practice

What should the first student from a city receive when no previous placement is known?

[Module guide](../../README.md) · [Next lesson](../02_Mathematical_Intuition/README.md)
