# LightGBM interview practice

Cover the answers and reproduce one calculation from each section.

## Theory

| Question | Answer |
|---|---|
| What makes a histogram useful? | After aggregation each feature needs a scan over candidate bins instead of individual rows. |
| Why can fewer bins hurt? | A predictive threshold can lie inside one bin. |
| Why is leaf-wise growth greedy? | It chooses the greatest current feasible improvement without searching future trees. |
| How do GOSS and EFB differ? | One samples rows using derivative magnitudes. The other combines mostly exclusive sparse columns. |
| Why keep Hessians? | They estimate local curvature and adjust the size of Newton steps. |

## Mathematics

| Question | Answer |
|---|---|
| What is the leaf value at G=6, H=2 and L2=1? | −6/3 = −2. |
| What does L1=1 change? | Soft thresholding reduces the numerator to 5, giving −5/3. |
| A parent has gradient 10 and one child has 13. What is the sibling sum? | −3. Signed gradients can cancel. |
| At p=0.2 with y=1, what are g and h? | −0.8 and 0.16 for ordinary binary log loss. |
| How many leaves fit under depth four? | At most 16, even when num_leaves is larger. |

## Coding

| Challenge | Check |
|---|---|
| Implement cumulative bin counts. | Use bincount then cumsum. Compare the final count with the row count. |
| Prevent leakage in early stopping. | Make the stopping split inside training and keep the outer holdout untouched. |
| Check a saved Booster. | Compare raw predictions before and after reload with identical feature order. |
| Test a monotonic constraint. | Increase only one constrained coordinate and check all successive differences. |
| Validate ranking groups. | Keep queries contiguous and assert that group sizes sum to row count. |

## Scenarios

| Scenario | Answer |
|---|---|
| A rare-event model has 99% accuracy. What next? | Check prevalence, PR-AUC and confusion counts at relevant thresholds. |
| The service sees a new contract. | Reject or deliberately map it, monitor frequency and version the vocabulary. |
| DART ignores early stopping. | Use a fixed budget selected on validation data or switch to standard boosting. |
| GPU training is slower. | Separate transfer and initialization costs from training and check dataset size. |
| Scores drift without outcomes. | Investigate features and pipeline changes. Collect labels before concluding accuracy fell. |

[Five traps](../INTERVIEW_TRAPS.md) · [Module guide](../README.md)
