# 12 · Interview Questions

**Goal** — Defend a model choice with evidence.

## Explain the algorithm

| Question | Answer |
|---|---|
| Why the name CatBoost? | It means categorical boosting, reflecting built-in processing of categorical features. |
| What is ordered boosting? | For a training row, estimate the gradient using a prediction from earlier examples in a permutation. |
| What is prediction shift? | A training prediction can depend on its own target through fitting, changing its distribution relative to predictions on unseen rows. |
| What is a CTR? | A categorical statistic such as a smoothed proportion of earlier matching rows above a target border. Frequency-based variants also exist. |
| What makes a tree symmetric? | All nodes at a given depth use the same split condition. |
| Why can categorical performance improve? | Smoothing and permutation-based statistics share evidence while limiting direct self-label leakage. |
| Is manual one-hot encoding required? | No. Declare categorical columns and let CatBoost select the eligible transformations. |
| CatBoost, XGBoost or LightGBM? | Compare native category handling, tree growth, validation quality, memory and latency on matched splits. |
| When might you avoid CatBoost? | Prefer a simpler model if it meets the target under a tight inference, memory or interpretability budget. |

## Solve a follow-up

| Challenge | Answer |
|---|---|
| A new key has zero history. What is its smoothed statistic? | The prior, assuming positive prior strength. |
| Two earlier matches contain one positive. Prior 0.25 and strength 2. | (1+0.5)/(2+2)=0.375. |
| How many slots at depth seven? | 128, with some potentially empty. |
| How can you test for encoder leakage? | Change a target and verify all prefix outputs through its own position remain identical. |
| Why can a SHAP sum be negative? | The binary raw score is a logit, which can be negative. |
| How should you tune a threshold? | Use a separate validation set and preserve the final test set. |
| Why can a ranker score poorly despite good global accuracy? | Order must be correct within each query. |
| Why compare Plain and Ordered explicitly? | Defaults depend on settings. Declare the mode and hold other choices fixed. |
| What happens to a missing categorical value? | Our preprocessing converts it to a stable string before Pool construction. |
| Is an unseen category the same as a missing category? | No. A new identity and absent information have different meanings. |
| How do you test serialization? | Compare predictions on identical records before and after loading the saved model. |

Try the [five interview traps](../../INTERVIEW_TRAPS.md) and the [comparison table](../../README.md#core-idea).

## Check the calculation

```python
print((1 + 2*.25)/(2 + 2), 2**7)
```

0.375 and 128. Explain both numbers without looking at the table.

[Explore the implementation](../../production/tests/test_catboost_module.py)

## Practice

Which result from the fraud project best demonstrates a limitation of the chosen evaluation procedure?

[Module guide](../../README.md) · [Previous lesson](../11_Production/README.md) · [Interview traps](../../INTERVIEW_TRAPS.md)
