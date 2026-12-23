# 4 · Linkage Methods

**Goal** — Calculate all five linkage methods.

Open the notebook [five linkages](five_linkages.ipynb).

Compare clusters U={0,2} and V={7,10}. Their cross-distances are 7,10,5,8. Their means are 1 and 8.5. The final merge depends on the definition of closeness.

| Method | Rule | Worked height | Behavior |
|---|---|---:|---|
| Single | Smallest cross-distance | min(7,10,5,8)=5 | A single bridge can join long chains |
| Complete | Largest cross-distance | max(7,10,5,8)=10 | A distant point can delay a merge |
| Average | Mean of all cross-distances | 30/4=7.5 | Every cross-pair contributes |
| Centroid | Euclidean distance between means | 8.5−1=7.5 | Centers can hide within-group spread |
| Ward | Smallest increase in within-cluster squared error | √112.5≈10.607 | Favors compact Euclidean groups |

![Same points and five different final heights](../../outputs/visualizations/linkages.png)

## Why average and centroid sometimes differ

The equal answers above are a coincidence of the ordered one-dimensional groups. Take U={−2,2} and V={0}. Average linkage gives (2+2)/2=2. Centroid distance is zero. For a merged group U∪V and a third group W, average linkage weights the previous distances by group sizes. If U has three points and V has one, distances 4 and 8 become (3×4+8)/4=5.

## Derive Ward’s cost

Write S(U) for the sum of squared deviations from the mean. Moving the reference from μᵤ to the combined mean m adds nᵤ‖μᵤ−m‖² because the centered deviations sum to zero. Add the corresponding term for V and substitute the weighted mean for m.

$$\Delta S=S(U\cup V)-S(U)-S(V)=\frac{n_U n_V}{n_U+n_V}\|\mu_U-\mu_V\|^2.$$

Here ΔS=(2×2/4)×7.5²=56.25. The SciPy Ward height is √(2ΔS). To recover the increase in squared error, square the height and divide by two. Ward and centroid require Euclidean geometry. See [SciPy linkage conventions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html).

## When heights go backward

For (0,0), (2,0), (1,1.8) the closest pair is the first two at distance 2. Their centroid (1,0) is only 1.8 from the remaining point. This reversal is called an inversion. Prefer a merge-count cut when the recorded heights decrease.

## Practice

For two singleton clusters at distance 6, calculate Ward’s height and its increase in squared error separately.

[Module guide](../../README.md) · [Previous lesson](../03_Internal_Working/README.md) · [Next lesson](../05_From_Scratch/README.md)
