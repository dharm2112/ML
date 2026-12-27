# 2 · Mathematical Foundation

**Goal** — Calculate core and reachability distances.

Open the notebook [core distance](core_distance.ipynb).

## Start with a metric

For vectors x and y, Minkowski distance with exponent p≥1 is $(\sum_j |x_j-y_j|^p)^{1/p}$. Manhattan uses p=1 and Euclidean uses p=2. From (0,0) to (3,4) those distances are 7 and 5. Changing the metric changes the neighborhood.

Let M be max_eps and m be min_samples. The closed neighborhood is $N_M(o)=\{q:d(o,q)\le M\}$. Count the query itself. Sort the distances from o, including the zero self-distance. If at least m observations lie within M, the **core distance** c(o) is the m-th smallest distance. Otherwise it is undefined, recorded as infinity.

## Why a maximum?

For a processed point o to offer a path to an unprocessed neighbor q, the radius must both make o core and include q. The smallest radius meeting both conditions is

$$r(q\mid o)=\max\{c(o),d(o,q)\}.$$

Only finite-core sources offer updates within M. Several sources can propose values. Keep the smallest offer received before processing q. Its source becomes the predecessor. Core distance depends on the source neighborhood. Recorded reachability also depends on the traversal.

## Work one example

Use input coordinates [0,10,1,3,12,15,30], m=3 and M=5. At coordinate 0 the sorted in-range distances are [0,1,3], so c(0)=3. Reaching 1 costs max(3,1)=3. At coordinate 1 the distances are [0,1,2], so c(1)=2. Reaching 3 from there costs max(2,2)=2, improving the original offer of 3.

At coordinate 30 only the point itself is in range. Its core distance is infinite. At coordinate 0 the core distance is finite even though its initial reachability is infinite.

## Practice

Find the core distance at 12. What offer can it make to 15?

[Module guide](../../README.md) · [Previous lesson](../01_Introduction/README.md) · [Next lesson](../03_Internal_Working/README.md)
