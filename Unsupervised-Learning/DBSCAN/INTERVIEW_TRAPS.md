# DBSCAN interview traps

## 1. Does MinPts=5 require five other observations?

The unweighted count includes the query itself. Four other points inside or on the radius are enough. In the [k-distance notebook](theory/06_Hyperparameter_Tuning/k_distance.ipynb) passing the training matrix explicitly to kneighbors includes self.

**Follow-up** — If the query method excludes self, use the fourth other neighbor instead.

## 2. Is the first noise label permanent?

Point 0 in the [animation](outputs/visualizations/expansion.gif) initially lacks support. A later core reaches it and assigns it as border. Visited and assigned are separate states.

**Follow-up** — Which bug appears if your queue ignores every visited point? Some border rows remain noise.

## 3. Can a shared border connect two clusters?

Only cores expand. A shared border may join the first cluster that reaches it. Reversing row order can change its membership without merging the core components.

**Follow-up** — Compare co-membership with an endpoint in the [shared-border notebook](theory/08_Advanced_Concepts/shared_border.ipynb).

## 4. Does the highest silhouette identify the right model?

K-Means scored 0.488 on the moons and DBSCAN scored 0.331. Only DBSCAN recovered both arcs in this pairwise comparison. Always report coverage and inspect geometry.

**Follow-up** — Excluding difficult noise rows can make an internal score look better while serving fewer observations.

## 5. Does a −1 prediction mean fraud?

The [transaction example](theory/11_Projects/README.md) flagged four ordinary rows and missed three positives. Density measures isolation in the supplied feature space. It cannot establish intent.

**Follow-up** — The [API](production/README.md) returns −1 if no saved core matches. Even many identical new observations cannot form a new group under that rule.

[50 interview questions](theory/14_Interview_Questions/README.md) · [Module guide](README.md)
