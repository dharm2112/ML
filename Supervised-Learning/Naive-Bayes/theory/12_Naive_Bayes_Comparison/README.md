# 12 · Choosing between the five models

Start by asking what one feature value means. The encoding determines which likelihood is plausible.

| Model | Input and assumption | Stabilizer | Correct on 90 digits |
|---|---|---|---:|
| Gaussian | Continuous bell-shaped measurements | Variance floor | 69 |
| Multinomial | Nonnegative counts, repeated draws | α per vocabulary item | 86 |
| Bernoulli | Independent on/off indicators | α for each binary outcome | 87 |
| Categorical | One level per column | α for each allowed level | 86 |
| Complement | Nonnegative counts scored against other classes | α and optional weight normalization | 86 |

[The comparison](../../examples/projects.py) restricts handwritten digits to 3 and 8. It uses identical stratified splits and training folds. Gaussian uses raw intensity, Bernoulli thresholds above 7.5, categorical reserves levels 0–16, and count models use intensity as a weight. Each representation discards or assumes something different. One more correct prediction gives little evidence of a universal advantage.

## Resource costs

For C classes and d features, means and variances or per-class term tables use O(Cd) space. Categorical tables use O(C Σ Kⱼ). Dense prediction costs O(Cd) per row. Sparse count scoring can visit only nonzero entries. Bernoulli can precompute the all-absent baseline and add log odds for active entries. Complement counts follow by subtracting each class from global totals.

## Try it yourself

Use [the saved folds](../../outputs/projects.json) to rank the models by mean validation macro F1. Compare with log loss. Explain why a very confident error matters.

[Module guide](../../README.md) · [Next lesson](../13_Data_Preprocessing/README.md)
