# K-nearest neighbors · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](from-scratch/knn.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Can an odd k still give a tie?

With k=5, classes A, B and C can receive 2, 2 and 1 votes. Odd k prevents equal counts only in a two-class unweighted vote. Even then, distance weighting can produce equal total weights.

**Follow-up** Give a binary example. One A neighbor at distance 1 balances two B neighbors at distance 2 under inverse-distance weights.

## 2. What happens when the query exactly matches records with conflicting labels?

In the local distance-weighted implementation, only zero-distance neighbors inside the selected k receive weight. Two exact matches labeled A and B yield .5 each even if a third point is very close. The winning class then depends on the tie rule.

**Follow-up** What if there are more exact matches than k? Stable sorting retains input order among equal distances. Shuffling can change which labels enter the vote.

## 3. Can one-neighbor training accuracy be below 100%?

Yes. Two identical inputs with opposite labels cannot both be classified correctly by the same deterministic feature-only rule. Querying training rows while excluding the row itself also changes the result.

**Follow-up** How should you evaluate repeated observations from one person? Keep each person in one fold when deployment targets new people.

## 4. Can scaling change which point is closest without moving the query?

For a query at (0,0), A=(3,0) and B=(0,2), Euclidean distance favors B. Dividing the first coordinate by ten makes A only .3 away. Scaling implicitly sets relative feature weights.

**Follow-up** Where do you fit the scaler during validation? Inside each training fold, including when tuning k.

## 5. When do cosine and Euclidean distance return the same neighbors?

For nonzero vectors normalized to unit length, squared Euclidean distance equals twice cosine distance. A cosine similarity of .8 gives squared distance .4. Ranking is identical up to ties.

**Follow-up** Will inverse-distance votes match? The distances transform nonlinearly, so their inverse weights can change the winning class.

## Further reading

- [Nearest-neighbor search and distance weighting](https://scikit-learn.org/stable/modules/neighbors.html)
- [KNeighborsClassifier and equal-distance ties](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
